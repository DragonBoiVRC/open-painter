//! Undo and redo: the per-set history of document edits and paint strokes, and the
//! cross-set order that decides which texture set an undo lands in.

use crate::paint::PaintOp;
use crate::{App, MAX_HISTORY};
use op_core::Document;

/// One undoable step. Structure edits store both document states; stroke steps are
/// kept on the GPU (texture snapshots) and only counted here, in order.
pub(crate) enum Hist {
    Doc { before: Document, after: Document },
    Stroke,
}

impl App {
    pub(crate) fn clear_redo(&mut self) {
        if !self.redo.is_empty() {
            self.redo.clear();
            self.pending.push(PaintOp::DropRedo);
        }
        self.drop_other_redo();
    }

    pub(crate) fn push_hist(&mut self, h: Hist) {
        self.undo.push(h);
        self.hist_order.push(self.active);
        if self.undo.len() > MAX_HISTORY {
            self.undo.remove(0);
            // The oldest entry of this set is the first one in the order list that names it.
            if let Some(at) = self.hist_order.iter().position(|s| *s == self.active) {
                self.hist_order.remove(at);
            }
        }
        self.clear_redo();
        self.modified = true;
    }

    /// Tell the GPU which node ids history may still resurrect, so it can free the rest.
    pub(crate) fn send_gc(&mut self) {
        let mut keep = self.doc.ids();
        for h in self.undo.iter().chain(&self.redo) {
            if let Hist::Doc { before, after } = h {
                keep.extend(before.ids());
                keep.extend(after.ids());
            }
        }
        keep.sort_unstable();
        keep.dedup();
        self.pending.push(PaintOp::Gc(keep));
    }

    /// Record a structural edit that already happened (`before` is the state prior to it).
    pub(crate) fn record(&mut self, before: Document) {
        if self.doc != before {
            self.thumbs_dirty();
            let after = self.doc.clone();
            self.push_hist(Hist::Doc { before, after });
            self.send_gc();
        }
    }

    pub(crate) fn edit(&mut self, f: impl FnOnce(&mut Document)) {
        let before = self.doc.clone();
        f(&mut self.doc);
        self.record(before);
    }

    pub(crate) fn fix_selection(&mut self) {
        if self.selected.is_some_and(|id| self.doc.find(id).is_none()) {
            self.selected = None;
        }
    }

    /// Undo the most recent edit in any texture set, switching to its set first.
    pub(crate) fn do_undo(&mut self) {
        eprintln!("[undo] requested: hist_order={:?} undo={} active={}", self.hist_order, self.undo.len(), self.active);
        let Some(&set) = self.hist_order.last() else { return };
        if set != self.active {
            self.switch_set(set);
        }
        self.hist_order.pop();
        self.redo_order.push(set);
        self.undo_here();
    }

    pub(crate) fn do_redo(&mut self) {
        let Some(&set) = self.redo_order.last() else { return };
        if set != self.active {
            self.switch_set(set);
        }
        self.redo_order.pop();
        self.hist_order.push(set);
        self.redo_here();
    }

    pub(crate) fn can_undo(&self) -> bool {
        !self.hist_order.is_empty()
    }

    pub(crate) fn can_redo(&self) -> bool {
        !self.redo_order.is_empty()
    }

    pub(crate) fn undo_here(&mut self) {
        match self.undo.pop() {
            Some(Hist::Doc { before, after }) => {
                self.doc = before.clone();
                self.redo.push(Hist::Doc { before, after });
                self.fix_selection();
                self.send_gc();
                self.modified = true;
            }
            Some(Hist::Stroke) => {
                eprintln!("[undo] queued stroke undo");
                self.pending.push(PaintOp::UndoStroke);
                self.redo.push(Hist::Stroke);
                self.modified = true;
            }
            None => {}
        }
    }

    pub(crate) fn redo_here(&mut self) {
        match self.redo.pop() {
            Some(Hist::Doc { before, after }) => {
                self.doc = after.clone();
                self.undo.push(Hist::Doc { before, after });
                self.fix_selection();
                self.send_gc();
                self.modified = true;
            }
            Some(Hist::Stroke) => {
                self.pending.push(PaintOp::RedoStroke);
                self.undo.push(Hist::Stroke);
                self.modified = true;
            }
            None => {}
        }
    }
}
