//! "History": every edit, oldest first. Click one to go back (or forward) to just after it.

use crate::{App, Hist};
use op_core::Document;

impl App {
    pub(crate) fn history_panel(&mut self, ui: &mut egui::Ui) {
        // The order across texture sets; each set's stacks hold the entries themselves.
        let mut used = std::collections::HashMap::<usize, usize>::new();
        let mut done = Vec::new();
        for &set in &self.hist_order {
            let k = used.entry(set).or_default();
            done.push(self.history_label(set, *k, false));
            *k += 1;
        }
        let mut used = std::collections::HashMap::<usize, usize>::new();
        let mut undone = Vec::new();
        for &set in self.redo_order.iter().rev() {
            // `redo` stacks pop from the end, so the next one to redo is the last.
            let k = used.entry(set).or_default();
            undone.push(self.history_label(set, *k, true));
            *k += 1;
        }
        let (at, mut go) = (done.len(), None);
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            if ui.selectable_label(at == 0, "Start").clicked() {
                go = Some(0);
            }
            for (i, label) in done.iter().chain(&undone).enumerate() {
                let text = egui::RichText::new(label);
                if ui.selectable_label(at == i + 1, if i < at { text } else { text.weak() }).clicked() {
                    go = Some(i + 1);
                }
            }
        });
        if let Some(to) = go {
            for _ in to..at {
                self.do_undo();
            }
            for _ in at..to {
                self.do_redo();
            }
        }
    }

    fn history_label(&self, set: usize, k: usize, redo: bool) -> String {
        let parked = self.parked.get(set).and_then(Option::as_ref);
        let entry = match (set == self.active, redo) {
            (true, false) => self.undo.get(k),
            (true, true) => self.redo.iter().rev().nth(k),
            (false, false) => parked.and_then(|s| s.undo.get(k)),
            (false, true) => parked.and_then(|s| s.redo.iter().rev().nth(k)),
        };
        let what = match entry {
            Some(Hist::Stroke) => "Paint stroke".into(),
            Some(Hist::Doc { before, after }) => describe(before, after),
            None => "Edit".into(),
        };
        if self.parked.len() > 1 { format!("{what}  ({})", self.set_name(set)) } else { what }
    }
}

/// A short name for a change to the layer stack.
fn describe(before: &Document, after: &Document) -> String {
    let (old, new) = (before.ids(), after.ids());
    let name = |d: &Document, id| d.find(id).map_or_else(String::new, |n| n.name.clone());
    if let Some(&id) = new.iter().find(|i| !old.contains(i)) {
        return format!("Add '{}'", name(after, id));
    }
    if let Some(&id) = old.iter().find(|i| !new.contains(i)) {
        return format!("Delete '{}'", name(before, id));
    }
    // Deepest first, so a change inside a group names the layer rather than the group.
    let changed = new.iter().rev().find(|&&id| match (before.find(id), after.find(id)) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    });
    match changed {
        Some(&id) => format!("Change '{}'", name(after, id)),
        None => "Reorder layers".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::describe;
    use op_core::{Document, NodeKind};

    #[test]
    fn edits_are_named_after_their_layer() {
        let mut a = Document::default();
        let id = a.add(None, None, "rust", NodeKind::Paint);
        let mut b = a.clone();
        b.find_mut(id).unwrap().opacity = 0.5;
        assert_eq!(describe(&a, &b), "Change 'rust'");
        assert_eq!(describe(&Document::default(), &a), "Add 'rust'");
        assert_eq!(describe(&a, &Document::default()), "Delete 'rust'");
    }
}
