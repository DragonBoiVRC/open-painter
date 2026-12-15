//! Rebindable keyboard shortcuts. Each action has one or two default keys; the user's choice
//! replaces them and is kept in `shortcuts.json`.

use egui::{Key, Modifiers};
use std::collections::BTreeMap;

macro_rules! actions {
    ($($name:ident $label:literal [$($key:literal),+])+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Action { $($name),+ }
        /// Every action with its label (also its name in the settings file) and default keys.
        pub const ACTIONS: &[(Action, &str, &[&str])] = &[$((Action::$name, $label, &[$($key),+])),+];
    };
}

actions! {
    Undo "Undo" ["Ctrl+Z"]
    Redo "Redo" ["Ctrl+Shift+Z", "Ctrl+Y"]
    New "New project" ["Ctrl+N"]
    Open "Open" ["Ctrl+O"]
    Save "Save" ["Ctrl+S"]
    SaveAs "Save as" ["Ctrl+Shift+S"]
    Export "Export textures" ["Ctrl+E"]
    Quit "Quit" ["Ctrl+Q"]
    Duplicate "Duplicate layer" ["Ctrl+D"]
    Group "Group layers" ["Ctrl+G"]
    Delete "Delete layer" ["Delete"]
    Rename "Rename layer" ["F2"]
    NextSet "Next texture set" ["Ctrl+PageDown"]
    PrevSet "Previous texture set" ["Ctrl+PageUp"]
    HideSet "Hide or show the active material" ["H"]
    ShowAll "Show all materials" ["Shift+H"]
    Panels "Hide or show all panels" ["Tab"]
    ViewBoth "3D and 2D views" ["F1"]
    View3d "3D view only" ["F3"]
    View2d "Show the 2D view" ["F4"]
    Paint "Paint" ["P", "1"]
    Erase "Erase" ["E", "2"]
    Smudge "Smudge" ["S", "3"]
    Clone "Clone" ["K", "4"]
    Project "Projection" ["J", "5"]
    Fill "Fill" ["G", "6"]
    HideTool "Hide parts" ["7"]
    GeometryMask "Geometry mask" ["8"]
    Smaller "Smaller brush" ["["]
    Larger "Larger brush" ["]"]
    Symmetry "Toggle symmetry" ["L"]
    QuickMask "Quick mask on or off" ["Y"]
    QuickEdit "Edit the quick mask" ["U"]
    CycleView "Cycle channel views" ["C"]
    MaskView "Show the layer's mask" ["\\"]
    Wireframe "Mesh edges" ["W"]
    Frame "Frame the model" ["F"]
    Render "Render preview" ["F10"]
    SaveImage "Save the 3D view as a picture" ["F12"]
}

/// "Ctrl+Shift+Z" as modifiers and a key (Ctrl is Cmd on a Mac).
pub fn parse(text: &str) -> Option<(Modifiers, Key)> {
    let mut mods = Modifiers::NONE;
    let mut rest = text;
    loop {
        if let Some(r) = rest.strip_prefix("Ctrl+") {
            (mods.command, rest) = (true, r);
        } else if let Some(r) = rest.strip_prefix("Shift+") {
            (mods.shift, rest) = (true, r);
        } else if let Some(r) = rest.strip_prefix("Alt+") {
            (mods.alt, rest) = (true, r);
        } else {
            return Key::from_name(rest).map(|k| (mods, k));
        }
    }
}

pub fn format(mods: Modifiers, key: Key) -> String {
    let mut s = String::new();
    for (on, name) in [(mods.command || mods.ctrl, "Ctrl+"), (mods.shift, "Shift+"), (mods.alt, "Alt+")] {
        if on {
            s.push_str(name);
        }
    }
    s + key.symbol_or_name()
}

/// The user's changes: action label to its keys (empty means unbound).
#[derive(Default)]
pub struct Bindings {
    changed: BTreeMap<String, Vec<String>>,
}

impl Bindings {
    pub fn from_json(text: &str) -> Self {
        Self { changed: serde_json::from_str(text).unwrap_or_default() }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.changed).unwrap_or_default()
    }

    pub fn keys(&self, label: &str, defaults: &[&str]) -> Vec<String> {
        self.changed.get(label).cloned().unwrap_or_else(|| defaults.iter().map(|s| s.to_string()).collect())
    }

    /// Give `action` the key `text`, taking it from whatever else had it. Returns those labels.
    pub fn set(&mut self, action: Action, text: &str) -> Vec<&'static str> {
        let want = parse(text);
        let mut taken = Vec::new();
        for &(a, label, defaults) in ACTIONS {
            let keys = self.keys(label, defaults);
            if a == action {
                self.changed.insert(label.into(), vec![text.into()]);
            } else if keys.iter().any(|k| parse(k) == want) {
                self.changed.insert(label.into(), keys.into_iter().filter(|k| parse(k) != want).collect());
                taken.push(label);
            }
        }
        taken
    }

    pub fn reset(&mut self) {
        self.changed.clear();
    }

    /// The actions whose keys went down this frame; their events are taken so nothing else acts on
    /// them. While a text field has focus only Ctrl shortcuts fire.
    pub fn pressed(&self, input: &mut egui::InputState, typing: bool) -> Vec<Action> {
        let bound: Vec<(Action, Modifiers, Key)> = ACTIONS
            .iter()
            .flat_map(|&(a, label, defaults)| self.keys(label, defaults).into_iter().filter_map(move |k| parse(&k).map(|(m, k)| (a, m, k))))
            .collect();
        let mut out = Vec::new();
        input.events.retain(|e| {
            let egui::Event::Key { key, pressed: true, modifiers, .. } = e else { return true };
            let hit = bound.iter().find(|(_, m, k)| {
                k == key && m.command == modifiers.command && m.shift == modifiers.shift && m.alt == modifiers.alt && (m.command || !typing)
            });
            out.extend(hit.map(|h| h.0));
            hit.is_none()
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_default_key_parses_and_is_used_once() {
        let mut seen = Vec::new();
        for (_, label, keys) in ACTIONS {
            for k in *keys {
                let p = parse(k).unwrap_or_else(|| panic!("{label}: {k}"));
                assert!(!seen.contains(&p), "{k} bound twice");
                assert_eq!(parse(&format(p.0, p.1)), Some(p), "{k}");
                seen.push(p);
            }
        }
    }

    #[test]
    fn rebinding_takes_the_key_from_its_old_owner_and_survives_a_save() {
        let mut b = Bindings::default();
        assert_eq!(b.set(Action::Frame, "E"), ["Erase"]);
        let b = Bindings::from_json(&b.to_json());
        assert_eq!(b.keys("Frame the model", &["F"]), ["E"]);
        assert_eq!(b.keys("Erase", &["E", "2"]), ["2"]);
    }
}
