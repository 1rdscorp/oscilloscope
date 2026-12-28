# SPDX-License-Identifier: GPL-3.0-or-later
"""Named set-ups: apply, save, rename, delete, exchange."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import ScopeSettings
from scopestudio.io.exporters import describe_settings
from scopestudio.io.paths import FileError
from scopestudio.io.presets import SUFFIX, Preset, PresetStore
from scopestudio.ui.dialogs.export import (
    add_row,
    make_form,
)
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.files import ask_open_path, ask_save_path, remember_folder
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import action_button

_FILTER = f"Presets (*{SUFFIX});;All files (*)"
_NAME = Qt.ItemDataRole.UserRole


class NameDialog(Dialog):
    """Name and description of a preset."""

    def __init__(
        self, state: AppState, title: str, action: str, name: str, description: str | None, parent: QWidget
    ) -> None:
        super().__init__(state, title, (420, 160), parent)
        self.name = QLineEdit(name)
        self.name.setMaxLength(100)
        self.name.setToolTip("Name in the list and in the menu, up to 100 characters")
        self.name.selectAll()
        self.description = QLineEdit(description or "")
        self.description.setToolTip("What the preset is for")
        form = make_form()
        add_row(form, "Name", self.name)
        if description is not None:
            add_row(form, "Description", self.description)
        self.body.addLayout(form)
        self.body.addStretch(1)
        accept = QDialogButtonBox.ButtonRole.AcceptRole
        self.accept_button = self.add_button(action, accept, f"{action} (Enter)", primary=True)
        self.accept_button.clicked.connect(self.accept)
        self.add_close_button("Cancel")
        self.name.textChanged.connect(self._check)
        self.name.returnPressed.connect(self.accept_button.click)
        self.description.returnPressed.connect(self.accept_button.click)
        self._check()

    def _check(self) -> None:
        self.accept_button.setEnabled(bool(self.name.text().strip()))


class PresetsDialog(Dialog):
    """List of the built-in and the user's presets."""

    help_anchor = "presets"
    applied = Signal(str)  # name
    changed = Signal()  # the user's presets, e.g. for a menu that lists them

    def __init__(
        self, state: AppState, parent: QWidget | None = None, *, store: PresetStore | None = None
    ) -> None:
        super().__init__(state, "Presets", (720, 520), parent)
        self.store = store or PresetStore()
        self._presets: dict[str, Preset] = {}
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Search")
        self.filter.setAccessibleName("Search the presets")
        self.filter.setToolTip("Show only presets that contain this word")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._filter)
        self.tree = self._make_tree()
        self.notice = Notice()
        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(self.filter)
        left.addWidget(self.tree, 1)
        columns = QHBoxLayout()
        columns.setSpacing(16)
        columns.addLayout(left, 1)
        columns.addWidget(self._make_details(), 1)
        self.body.addLayout(columns, 1)
        self.body.addWidget(self.notice)
        self._make_buttons()
        QShortcut(QKeySequence(Qt.Key.Key_F2), self, self.rename)
        self.reload()

    # -- construction ------------------------------------------------------------------

    def _make_tree(self) -> QTreeWidget:
        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        tree.setIndentation(14)
        tree.setAccessibleName("Presets")
        tree.setToolTip("A double click applies a preset")
        tree.currentItemChanged.connect(lambda *_: self._show_details())
        tree.itemActivated.connect(lambda *_: self.apply())
        return tree

    def _make_details(self) -> QWidget:
        details = QWidget()
        column = QVBoxLayout(details)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        self.name = label("", "heading")
        self.description = label("")
        self.summary = label("", "dim")
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self.name)
        column.addWidget(self.description)
        column.addWidget(self.summary)
        row = QHBoxLayout()
        self.update_button = action_button(
            "Update", "Store the present settings under this name", self.update_selected
        )
        self.rename_button = action_button("Rename…", "Give this preset another name (F2)", self.rename)
        self.delete_button = action_button("Delete", "Delete this preset", self.delete, emphasis="danger")
        for button in (self.update_button, self.rename_button, self.delete_button):
            row.addWidget(button)
        row.addStretch(1)
        column.addLayout(row)
        column.addStretch(1)
        return scrolled(details)

    def _make_buttons(self) -> None:
        role = QDialogButtonBox.ButtonRole
        tooltip = "Use the settings of the selected preset"
        self.apply_button = self.add_button("Apply", role.AcceptRole, tooltip, primary=True)
        self.apply_button.clicked.connect(self.apply)
        for text, tooltip, action in (
            ("Save current…", "Store the present settings as a new preset", self.save_current),
            ("Import…", "Add presets from a file", self.import_file),
            ("Export…", "Write your presets to a file for another PC", self.export_file),
        ):
            self.add_button(text, role.ActionRole, tooltip).clicked.connect(action)
        self.add_close_button()

    # -- list --------------------------------------------------------------------------

    def reload(self, select: str = "") -> None:
        """Read the presets again and select one."""
        select = select or (self.selected.name if self.selected else "")
        try:
            presets = self.store.presets()
        except FileError as error:
            self.notice.show_error(error)
            presets = []
        self._presets = {p.name: p for p in presets}
        self.tree.blockSignals(True)
        self.tree.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        own = [p for p in presets if not p.builtin]
        # What the user made comes first.
        for preset in [*own, *(p for p in presets if p.builtin)]:
            title = preset.group if preset.builtin else "Your presets"
            if title not in groups:
                groups[title] = self._add_group(title)
            item = QTreeWidgetItem(groups[title], [preset.name])
            item.setData(0, _NAME, preset.name)
            item.setToolTip(0, preset.description or preset.name)
            item.setSizeHint(0, QSize(0, self.fontMetrics().height() + 8))
        self.tree.expandAll()
        self.tree.blockSignals(False)
        self._filter(self.filter.text())
        self._select(select)

    def _add_group(self, title: str) -> QTreeWidgetItem:
        group = QTreeWidgetItem(self.tree, [title])
        font = QFont(self.tree.font())
        font.setBold(True)
        group.setFont(0, font)
        group.setFlags(Qt.ItemFlag.ItemIsEnabled)
        group.setSizeHint(0, QSize(0, self.fontMetrics().height() + 8))
        return group

    def _items(self) -> list[QTreeWidgetItem]:
        groups = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        return [group.child(i) for group in groups for i in range(group.childCount())]

    def _select(self, name: str) -> None:
        items = [i for i in self._items() if not i.isHidden()]
        chosen = next((i for i in items if i.data(0, _NAME) == name), items[0] if items else None)
        self.tree.setCurrentItem(chosen)
        self._show_details()

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for item in self._items():
            preset = self._presets[item.data(0, _NAME)]
            haystack = f"{preset.name} {preset.description} {preset.group}".lower()
            item.setHidden(not all(word in haystack for word in words))
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            group.setHidden(all(group.child(i).isHidden() for i in range(group.childCount())))
        current = self.tree.currentItem()
        if current is None or current.isHidden():
            self._select("")

    @property
    def selected(self) -> Preset | None:
        item = self.tree.currentItem()
        return self._presets.get(item.data(0, _NAME)) if item is not None else None

    def _show_details(self) -> None:
        preset = self.selected
        own = preset is not None and not preset.builtin
        self.apply_button.setEnabled(preset is not None)
        for button in (self.update_button, self.rename_button, self.delete_button):
            button.setVisible(own)
        if preset is None:
            self.name.setText("Nothing found" if self.filter.text() else "No preset")
            self.description.setText("Try another word." if self.filter.text() else "")
            self.summary.clear()
            return
        self.name.setText(preset.name)
        self.description.setText(preset.description or "No description.")
        self.summary.setText(_describe(preset.apply(self.state.settings)))

    # -- actions -----------------------------------------------------------------------

    def _attempt(self, action: Callable[[], None]) -> bool:
        """Run a file operation and show its problem, if any."""
        try:
            action()
        except FileError as error:
            self.notice.show_error(error)
            return False
        return True

    def apply(self) -> None:
        preset = self.selected
        if preset is None:
            return
        self.state.instrument.apply_settings(preset.apply(self.state.settings))
        self.notice.show_message("ok", f"The preset {preset.name} is in use.", "Undo with Ctrl+Z.")
        self.applied.emit(preset.name)

    def save_current(self) -> None:
        dialog = NameDialog(self.state, "Save preset", "Save", "", "", self)
        if dialog.exec():
            self.save_as(dialog.name.text(), dialog.description.text().strip())

    def save_as(self, name: str, description: str = "") -> None:
        """Store the present settings; asks before one of the user's presets is replaced."""
        existing = next((p for p in self._presets.values() if p.name.lower() == name.strip().lower()), None)
        overwrite = existing is not None and not existing.builtin
        if overwrite and not self._confirm("Replace preset", f"Replace the preset {existing.name}?"):
            return
        if self._attempt(
            lambda: self.store.save(name, self.state.settings, description, overwrite=overwrite)
        ):
            self.reload(" ".join(name.split()))
            self.notice.show_message("ok", f"The present settings are saved as {self.selected.name}.")
            self.changed.emit()

    def update_selected(self) -> None:
        preset = self.selected
        if preset is not None and not preset.builtin:
            self.save_as(preset.name, preset.description)

    def rename(self) -> None:
        preset = self.selected
        if preset is None or preset.builtin:
            return
        dialog = NameDialog(self.state, "Rename preset", "Rename", preset.name, None, self)
        if dialog.exec():
            self.rename_to(dialog.name.text())

    def rename_to(self, name: str) -> None:
        preset = self.selected
        assert preset is not None
        if self._attempt(lambda: self.store.rename(preset.name, name)):
            self.notice.clear()
            self.reload(" ".join(name.split()))
            self.changed.emit()

    def delete(self) -> None:
        preset = self.selected
        if preset is None or preset.builtin:
            return
        question = f"Delete the preset {preset.name}? This cannot be undone."
        if self._confirm("Delete preset", question) and self._attempt(lambda: self.store.delete(preset.name)):
            self.notice.clear()
            self.reload()
            self.changed.emit()

    def _confirm(self, title: str, question: str) -> bool:
        buttons = QMessageBox.StandardButton
        return (
            QMessageBox.question(self, title, question, buttons.Yes | buttons.No, buttons.No) == buttons.Yes
        )

    def import_file(self) -> None:
        path = ask_open_path(self.state, self, "Import presets", _FILTER)
        if path is not None:
            self.import_from(path)

    def import_from(self, path: Path, overwrite: bool = False) -> None:
        added: list[Preset] = []
        if self._attempt(lambda: added.extend(self.store.import_file(path, overwrite=overwrite))):
            remember_folder(self.state, path)
            self.reload(added[0].name)
            names = ", ".join(p.name for p in added)
            self.notice.show_message("ok", f"{len(added)} imported: {names}.")
            self.changed.emit()

    def export_file(self) -> None:
        own = [p.name for p in self._presets.values() if not p.builtin]
        selected = self.selected
        # A built-in preset can be passed on too, if it is the one selected.
        names = own if own else [selected.name] if selected else []
        if not names:
            self.notice.show_message("info", "There is no preset to export.")
            return
        stem = names[0] if len(names) == 1 else "presets"
        title = f"Export {len(names)} presets" if len(names) != 1 else "Export preset"
        path = ask_save_path(self.state, self, title, f"{stem}{SUFFIX}", _FILTER)
        if path is not None:
            self.export_to(path, names)

    def export_to(self, path: Path, names: list[str]) -> None:
        written: list[Path] = []
        if self._attempt(lambda: written.append(self.store.export_file(path, names))):
            remember_folder(self.state, written[0])
            count = f"{len(names)} presets are" if len(names) != 1 else "The preset is"
            self.notice.show_message("ok", f"{count} saved in {written[0].name}.", str(written[0].parent))


def _describe(settings: ScopeSettings) -> str:
    """The main settings, one per line."""
    rows = [f"{name}: {value}" for name, value in describe_settings(settings)]
    decoders = [d.protocol.upper() for d in settings.decoders if d.enabled]
    if decoders:
        rows.append(f"Decoder: {', '.join(decoders)}")
    if settings.measurements:
        rows.append(f"Measurements: {len(settings.measurements)}")
    if settings.spectrum.enabled:
        rows.append(f"Spectrum: {', '.join(settings.spectrum.sources)}")
    return "\n".join(rows)
