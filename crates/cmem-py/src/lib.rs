//! Python bindings for the convergent-memory core, installed as
//! `convergent_memory._core` and re-exported from the `convergent_memory`
//! package.
//!
//! The boundary is deliberately thin: Python gets the replica API (local
//! writes, no coordination), the sync surface (snapshots and deltas, plus a
//! bytes round-trip for persistence/transport), and read views — including
//! `causal_relation`, the primitive the semantic conflict layer is built
//! on. All CRDT semantics stay in Rust; Python never manipulates store
//! internals.
//!
//! In-process handoff between `Replica` objects avoids serialization
//! entirely (`snapshot()` / `apply_remote()` pass the Rust state by
//! reference); `to_bytes()` / `from_bytes()` (postcard) exist for
//! persistence and cross-process transport.

use cmem_clock::{CausalOrder, Hlc, ReplicaId};
use cmem_crdt::{Confidence, EdgeKind, EntryId, EntryView, MemoryStore, Status};
use cmem_replica::Replica;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn hlc_tuple(ts: Hlc) -> (u64, u32, u64) {
    (ts.physical, ts.logical, ts.replica.0)
}

fn confidence_from(value: f32) -> PyResult<Confidence> {
    if !value.is_finite() {
        return Err(PyValueError::new_err("confidence must be finite"));
    }
    Ok(Confidence::new(value))
}

fn status_str(status: Status) -> &'static str {
    match status {
        Status::Active => "active",
        Status::Superseded => "superseded",
    }
}

/// Identity of a memory entry: the (replica, counter) dot of the insert
/// that created it. Hashable and usable as a dict key.
#[pyclass(name = "EntryId", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyEntryId(EntryId);

#[pymethods]
impl PyEntryId {
    /// Id of the replica that created the entry.
    #[getter]
    fn replica(&self) -> u64 {
        self.0.0.replica.0
    }

    #[getter]
    fn counter(&self) -> u64 {
        self.0.0.counter
    }

    fn __repr__(&self) -> String {
        format!(
            "EntryId(replica={}, counter={})",
            self.0.0.replica.0, self.0.0.counter
        )
    }
}

/// An owned read-side snapshot of one entry.
#[pyclass(name = "Entry", frozen, get_all)]
pub struct PyEntry {
    id: PyEntryId,
    content: String,
    author: u64,
    /// HLC timestamp as (physical_ms, logical, replica).
    created_at: (u64, u32, u64),
    /// "active" or "superseded".
    status: String,
    confidence: f32,
    live: bool,
}

#[pymethods]
impl PyEntry {
    fn __repr__(&self) -> String {
        format!(
            "Entry({}, status={}, confidence={:.2}, content={:?})",
            self.id.__repr__(),
            self.status,
            self.confidence,
            self.content
        )
    }
}

fn to_entry(view: &EntryView) -> PyEntry {
    PyEntry {
        id: PyEntryId(view.id),
        content: view.content.to_string(),
        author: view.author.0,
        created_at: hlc_tuple(view.created_at),
        status: status_str(view.status).to_string(),
        confidence: view.confidence,
        live: view.live,
    }
}

/// A provenance edge. `kind` is "supersedes" or "conflicts_with".
#[pyclass(name = "Edge", frozen, get_all)]
pub struct PyEdge {
    from_id: PyEntryId,
    to_id: PyEntryId,
    kind: String,
    by: u64,
    at: (u64, u32, u64),
}

#[pymethods]
impl PyEdge {
    fn __repr__(&self) -> String {
        format!(
            "Edge({} -{}-> {})",
            self.from_id.__repr__(),
            self.kind,
            self.to_id.__repr__()
        )
    }
}

fn to_edge(edge: &cmem_crdt::Edge) -> PyEdge {
    PyEdge {
        from_id: PyEntryId(edge.from),
        to_id: PyEntryId(edge.to),
        kind: match edge.kind {
            EdgeKind::Supersedes => "supersedes",
            EdgeKind::ConflictsWith => "conflicts_with",
        }
        .to_string(),
        by: edge.by.0,
        at: hlc_tuple(edge.at),
    }
}

/// Opaque replica state (a full snapshot or a delta fragment — same type,
/// same merge). Serializable for persistence or cross-process transport.
#[pyclass(name = "StoreState")]
#[derive(Clone)]
pub struct PyStoreState(MemoryStore);

#[pymethods]
impl PyStoreState {
    /// Component-record count (size proxy).
    fn item_count(&self) -> usize {
        self.0.item_count()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = postcard::to_allocvec(&self.0)
            .map_err(|e| PyValueError::new_err(format!("serialization failed: {e}")))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        postcard::from_bytes(data)
            .map(PyStoreState)
            .map_err(|e| PyValueError::new_err(format!("deserialization failed: {e}")))
    }

    fn __repr__(&self) -> String {
        format!("StoreState({} records)", self.0.item_count())
    }
}

/// One agent's memory replica. Writes are accepted locally with no
/// coordination; replicas converge by exchanging snapshots
/// (`snapshot`/`apply_remote`) or deltas
/// (`take_pending_delta`/`apply_remote_delta`).
///
/// `replica_id` must be unique across the deployment — dot uniqueness and
/// LWW tie-breaking depend on it.
#[pyclass(name = "Replica")]
pub struct PyReplica {
    inner: Replica,
}

#[pymethods]
impl PyReplica {
    #[new]
    fn new(replica_id: u64) -> Self {
        Self {
            inner: Replica::system(ReplicaId(replica_id)),
        }
    }

    #[getter]
    fn replica_id(&self) -> u64 {
        self.inner.id().0
    }

    /// Record a new memory entry; returns its id.
    #[pyo3(signature = (content, confidence = 1.0))]
    fn insert(&mut self, content: String, confidence: f32) -> PyResult<PyEntryId> {
        Ok(PyEntryId(
            self.inner.insert(content, confidence_from(confidence)?),
        ))
    }

    /// "I now believe `content` instead of `old`": inserts the new entry,
    /// marks the old superseded, and records the provenance edge. Returns
    /// None if `old` is unknown here.
    #[pyo3(signature = (old, content, confidence = 1.0))]
    fn supersede(
        &mut self,
        old: &PyEntryId,
        content: String,
        confidence: f32,
    ) -> PyResult<Option<PyEntryId>> {
        Ok(self
            .inner
            .supersede(&old.0, content, confidence_from(confidence)?)
            .map(PyEntryId))
    }

    /// Hide an entry from the live set (history is retained).
    fn remove(&mut self, id: &PyEntryId) {
        self.inner.remove(&id.0);
    }

    /// Re-add a previously removed entry. False for unknown ids.
    fn restore(&mut self, id: &PyEntryId) -> bool {
        self.inner.restore(id.0)
    }

    /// `status` is "active" or "superseded". False for unknown ids.
    fn set_status(&mut self, id: &PyEntryId, status: &str) -> PyResult<bool> {
        let status = match status {
            "active" => Status::Active,
            "superseded" => Status::Superseded,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown status {other:?}; expected \"active\" or \"superseded\""
                )));
            }
        };
        Ok(self.inner.set_status(&id.0, status))
    }

    fn set_confidence(&mut self, id: &PyEntryId, confidence: f32) -> PyResult<bool> {
        Ok(self
            .inner
            .set_confidence(&id.0, confidence_from(confidence)?))
    }

    /// Record a detected semantic contradiction between two entries (the
    /// semantic layer's write path). False unless both entries are known.
    fn flag_conflict(&mut self, a: &PyEntryId, b: &PyEntryId) -> bool {
        self.inner.flag_conflict(&a.0, &b.0)
    }

    fn get(&self, id: &PyEntryId) -> Option<PyEntry> {
        self.inner.store().view(&id.0).map(|v| to_entry(&v))
    }

    fn is_live(&self, id: &PyEntryId) -> bool {
        self.inner.store().is_live(&id.0)
    }

    fn knows(&self, id: &PyEntryId) -> bool {
        self.inner.store().knows(&id.0)
    }

    /// Live entries with status "active" — the default query surface.
    fn active_entries(&self) -> Vec<PyEntry> {
        self.inner
            .store()
            .active_views()
            .map(|v| to_entry(&v))
            .collect()
    }

    /// Every entry known here, live or not (full history).
    fn all_entries(&self) -> Vec<PyEntry> {
        let store = self.inner.store();
        store
            .known_ids()
            .filter_map(|id| store.view(&id))
            .map(|v| to_entry(&v))
            .collect()
    }

    fn edges(&self) -> Vec<PyEdge> {
        self.inner.store().edges().map(to_edge).collect()
    }

    fn edges_of(&self, id: &PyEntryId) -> Vec<PyEdge> {
        self.inner
            .store()
            .edges_touching(&id.0)
            .map(to_edge)
            .collect()
    }

    /// True causal relationship between two entries, from their recorded
    /// insert-time contexts: "before" (a happened before b), "after",
    /// "concurrent", or "equal". None if either entry is unknown here.
    /// This — not timestamp proximity — is what "written concurrently"
    /// means for semantic conflict detection.
    fn causal_relation(&self, a: &PyEntryId, b: &PyEntryId) -> Option<&'static str> {
        self.inner
            .store()
            .causal_relation(&a.0, &b.0)
            .map(|order| match order {
                CausalOrder::Equal => "equal",
                CausalOrder::Before => "before",
                CausalOrder::After => "after",
                CausalOrder::Concurrent => "concurrent",
            })
    }

    /// Full state snapshot for a peer (or for persistence via `to_bytes`).
    fn snapshot(&self) -> PyStoreState {
        PyStoreState(self.inner.snapshot())
    }

    /// Merge a peer's full state.
    fn apply_remote(&mut self, state: &PyStoreState) {
        self.inner.apply_remote(&state.0);
    }

    /// Merge a peer's delta fragment (effective fragments are re-staged
    /// for transitive forwarding).
    fn apply_remote_delta(&mut self, fragment: &PyStoreState) {
        self.inner.apply_remote_delta(&fragment.0);
    }

    /// Everything written or learned (via deltas) since the last take;
    /// None if nothing changed.
    fn take_pending_delta(&mut self) -> Option<PyStoreState> {
        self.inner.take_pending_delta().map(PyStoreState)
    }

    fn __repr__(&self) -> String {
        format!(
            "Replica(id={}, live_entries={})",
            self.inner.id().0,
            self.inner.store().live_ids().count()
        )
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyReplica>()?;
    m.add_class::<PyEntryId>()?;
    m.add_class::<PyEntry>()?;
    m.add_class::<PyEdge>()?;
    m.add_class::<PyStoreState>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
