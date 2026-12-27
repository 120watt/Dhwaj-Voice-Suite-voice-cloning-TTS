import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pathlib import Path
from time import sleep
from typing import List, Set
from warnings import filterwarnings, warn

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf
import umap
from PyQt5.QtCore import Qt, QStringListModel
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QApplication, QDialog, QGridLayout, QVBoxLayout, QHBoxLayout, QComboBox, QPushButton,
    QCheckBox, QLabel, QProgressBar, QPlainTextEdit, QLineEdit, QFileDialog, QDesktopWidget,
    QStyle, QSpacerItem, QSizePolicy, QLayout
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from encoder.inference import plot_embedding_as_heatmap
from toolbox.utterance import Utterance

filterwarnings("ignore")

colormap = np.array([
    [255, 165, 0],
    [128, 0, 128],
    [0, 0, 255],
    [255, 140, 0],
    [75, 0, 130],
    [255, 99, 71],
    [138, 43, 226]
], dtype=np.float) / 255

default_text = (
    "Welcome to the Voice cloning toolbox!\n"
    "You can synthesize any text written here.\n"
)

class UI(QDialog):
    min_umap_points = 4
    max_log_lines = 5
    max_saved_utterances = 20

    def draw_utterance(self, utterance: Utterance, which):
        self.draw_spec(utterance.spec, which)
        self.draw_embed(utterance.embed, utterance.name, which)

    def draw_embed(self, embed, name, which):
        embed_ax, _ = self.current_ax if which == "current" else self.gen_ax
        embed_ax.figure.suptitle("" if embed is None else name, color="#ffffff")
        if len(embed_ax.images) > 0:
            embed_ax.images[0].colorbar.remove()
        embed_ax.clear()
        if embed is not None:
            plot_embedding_as_heatmap(embed, embed_ax)
            embed_ax.set_title("embedding", color="#ffffff")
            if embed_ax.images:
                embed_ax.images[0].set_clim(0.0, np.max(embed))
        embed_ax.set_aspect("equal", "datalim")
        embed_ax.set_xticks([])
        embed_ax.set_yticks([])
        embed_ax.figure.canvas.draw()

    def draw_spec(self, spec, which):
        _, spec_ax = self.current_ax if which == "current" else self.gen_ax
        spec_ax.clear()
        if spec is not None:
            spec_ax.imshow(spec, aspect="auto", interpolation="none", cmap="plasma")
            spec_ax.set_title("mel spectrogram", color="#ffffff")
        spec_ax.set_xticks([])
        spec_ax.set_yticks([])
        spec_ax.figure.canvas.draw()
        if which != "current":
            self.vocode_button.setDisabled(spec is None)

    def save_audio_file(self, wav, sample_rate):
        fpath, _ = QFileDialog.getSaveFileName(
            self,
            "Select a path to save the audio file",
            filter="Audio Files (*.flac *.wav)"
        )
        if fpath:
            if Path(fpath).suffix == "":
                fpath += ".wav"
            sf.write(fpath, wav, sample_rate)

    def setup_audio_devices(self, sample_rate):
        input_devices = []
        output_devices = []
        for device in sd.query_devices():
            try:
                sd.check_input_settings(device=device["name"], samplerate=sample_rate)
                input_devices.append(device["name"])
            except:
                pass
            try:
                sd.check_output_settings(device=device["name"], samplerate=sample_rate)
                output_devices.append(device["name"])
            except Exception as e:
                if device["name"] not in input_devices:
                    warn(f"Unsupported output device {device['name']} for the sample rate: {sample_rate}\nError: {str(e)}")
        if not input_devices:
            self.log("No audio input device detected. Recording may not work.")
            self.audio_in_device = None
        else:
            self.audio_in_device = input_devices[0]
        if not output_devices:
            self.log("No supported output audio devices found. Audio output may not work.")
            self.audio_out_devices_cb.addItems(["None"])
            self.audio_out_devices_cb.setDisabled(True)
        else:
            self.audio_out_devices_cb.clear()
            self.audio_out_devices_cb.addItems(output_devices)
            self.audio_out_devices_cb.currentTextChanged.connect(self.set_audio_device)
        self.set_audio_device()

    def set_audio_device(self):
        output_device = self.audio_out_devices_cb.currentText()
        if output_device == "None":
            output_device = None
        sd.default.device = (self.audio_in_device, output_device)

    def play(self, wav, sample_rate):
        try:
            sd.stop()
            sd.play(wav, sample_rate)
        except Exception as e:
            print(e)
            self.log("Error in audio playback. Try a different output device.")
            self.log("Your device must be connected before you start the toolbox.")

    def stop(self):
        sd.stop()

    def record_one(self, sample_rate, duration):
        self.record_button.setText("Recording...")
        self.record_button.setDisabled(True)
        self.log(f"Recording {duration} seconds of audio")
        sd.stop()
        try:
            wav = sd.rec(int(duration * sample_rate), sample_rate, 1)
        except Exception as e:
            print(e)
            self.log("Could not record anything. Is your recording device enabled?")
            return None
        for i in np.arange(0, duration, 0.1):
            self.set_loading(i, duration)
            sleep(0.1)
        self.set_loading(duration, duration)
        sd.wait()
        self.log("Done recording.")
        self.record_button.setText("Record")
        self.record_button.setDisabled(False)
        return wav.squeeze()

    @property
    def current_dataset_name(self):
        return self.dataset_box.currentText()

    @property
    def current_speaker_name(self):
        return self.speaker_box.currentText()

    @property
    def current_utterance_name(self):
        return self.utterance_box.currentText()

    def browse_file(self):
        fpath = QFileDialog().getOpenFileName(
            parent=self,
            caption="Select an audio file",
            filter="Audio Files (*.mp3 *.flac *.wav *.m4a)"
        )
        print("Browse clicked. File chosen:", fpath[0])
        return Path(fpath[0]) if fpath[0] != "" else None

    @staticmethod
    def repopulate_box(box, items, random=False):
        box.blockSignals(True)
        box.clear()
        for item in items:
            item = list(item) if isinstance(item, tuple) else [item]
            box.addItem(str(item[0]), *item[1:])
        if items:
            index = np.random.randint(len(items)) if random else 0
            box.setCurrentIndex(index)
        box.setDisabled(not items)
        box.blockSignals(False)

    def populate_browser(self, datasets_root: Path, recognized_datasets: List, level: int, random=True):
        if level <= 0:
            if datasets_root is not None:
                ds_list = [datasets_root.joinpath(d) for d in recognized_datasets]
                ds_list = [d.relative_to(datasets_root) for d in ds_list if d.exists()]
                self.browser_load_button.setDisabled(not ds_list)
            if datasets_root is None or not ds_list:
                msg = "You are set to go , hurray!!\n"
                msg += "You can record your own audio or browse your own files."
                self.log(msg)
                print(msg, file=sys.stderr)
                self.random_utterance_button.setDisabled(True)
                self.random_speaker_button.setDisabled(True)
                self.random_dataset_button.setDisabled(True)
                self.utterance_box.setDisabled(True)
                self.speaker_box.setDisabled(True)
                self.dataset_box.setDisabled(True)
                self.browser_load_button.setDisabled(True)
                self.auto_next_checkbox.setDisabled(True)
                return
            self.repopulate_box(self.dataset_box, ds_list, random)
        if level <= 1:
            spk_root = datasets_root.joinpath(self.current_dataset_name)
            spk_list = [d.stem for d in spk_root.glob("*") if d.is_dir()]
            self.repopulate_box(self.speaker_box, spk_list, random)
        if level <= 2:
            utt_root = datasets_root.joinpath(self.current_dataset_name, self.current_speaker_name)
            exts = ['mp3','flac','wav','m4a']
            utt_list = []
            for e in exts:
                utt_list.extend(utt_root.glob(f"**/*.{e}"))
            utt_list = [u.relative_to(utt_root) for u in utt_list]
            self.repopulate_box(self.utterance_box, utt_list, random)

    def browser_select_next(self):
        index = (self.utterance_box.currentIndex() + 1) % len(self.utterance_box)
        self.utterance_box.setCurrentIndex(index)

    @property
    def current_encoder_fpath(self):
        return self.encoder_box.itemData(self.encoder_box.currentIndex())

    @property
    def current_synthesizer_fpath(self):
        return self.synthesizer_box.itemData(self.synthesizer_box.currentIndex())

    @property
    def current_vocoder_fpath(self):
        return self.vocoder_box.itemData(self.vocoder_box.currentIndex())

    def populate_models(self, models_dir: Path):
        encoders = list(models_dir.glob("*/encoder.pt"))
        if not encoders:
            raise Exception(f"No encoder models found in {models_dir}")
        self.repopulate_box(self.encoder_box, [(f.parent.name, f) for f in encoders])
        synthesizers = list(models_dir.glob("*/synthesizer.pt"))
        if not synthesizers:
            raise Exception(f"No synthesizer models found in {models_dir}")
        self.repopulate_box(self.synthesizer_box, [(f.parent.name, f) for f in synthesizers])
        vocoders = list(models_dir.glob("*/vocoder.pt"))
        voc_list = [(f.parent.name, f) for f in vocoders] + [("Griffin-Lim", None)]
        self.repopulate_box(self.vocoder_box, voc_list)

    @property
    def selected_utterance(self):
        return self.utterance_history.itemData(self.utterance_history.currentIndex())

    def register_utterance(self, utterance: Utterance):
        self.utterance_history.blockSignals(True)
        self.utterance_history.insertItem(0, utterance.name, utterance)
        self.utterance_history.setCurrentIndex(0)
        self.utterance_history.blockSignals(False)
        if self.utterance_history.count() > self.max_saved_utterances:
            self.utterance_history.removeItem(self.max_saved_utterances)
        self.play_button.setDisabled(False)
        self.generate_button.setDisabled(False)
        self.synthesize_button.setDisabled(False)

    def log(self, line, mode="newline"):
        if mode == "newline":
            self.logs.append(line)
            if len(self.logs) > self.max_log_lines:
                self.logs.pop(0)
        elif mode == "append":
            self.logs[-1] += line
        elif mode == "overwrite":
            self.logs[-1] = line
        text = "\n".join(self.logs)
        self.log_window.setText(text)
        self.app.processEvents()

    def set_loading(self, value, maximum=1):
        self.loading_bar.setValue(int(value * 100))
        self.loading_bar.setMaximum(int(maximum * 100))
        self.loading_bar.setTextVisible(value != 0)
        self.app.processEvents()

    def populate_gen_options(self, seed, trim_silences):
        pass

    def update_seed_textbox(self):
        pass

    def reset_interface(self):
        self.draw_embed(None, None, "current")
        self.draw_embed(None, None, "generated")
        self.draw_spec(None, "current")
        self.draw_spec(None, "generated")
        self.set_loading(0)
        self.play_button.setDisabled(True)
        self.generate_button.setDisabled(True)
        self.synthesize_button.setDisabled(True)
        self.vocode_button.setDisabled(True)
        self.replay_wav_button.setDisabled(True)
        self.export_wav_button.setDisabled(True)
        self.logs = []
        for _ in range(self.max_log_lines):
            self.log("")

    def __init__(self):
        self.app = QApplication(sys.argv)
        super().__init__(None)
        self.setWindowTitle("Dhwaj Voice Cloning Toolbox")
        self.setWindowIcon(QIcon("toolbox/icon.png"))
        self.setStyleSheet("""
            QDialog {
                background-color: #2b2b2b;
                color: #ffffff;
                border: 2px solid #ff4500;
            }
            QLabel {
                color: #ffffff;
            }
            QPushButton {
                background-color: #3b3b3b;
                color: #ffffff;
                border: 1px solid #555;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #4a4a4a;
            }
            QLineEdit, QPlainTextEdit, QComboBox {
                background-color: #3c3b3c;
                color: #ffffff;
                border: 1px solid #555;
            }
            QProgressBar {
                background-color: #444444;
                color: #ffffff;
            }
        """)
        root_layout = QGridLayout()
        self.setLayout(root_layout)
        self.random_seed_checkbox = QCheckBox("Random seed:")
        self.random_seed_checkbox.hide()
        self.trim_silences_checkbox = QCheckBox("Enhance vocoder output")
        self.trim_silences_checkbox.hide()
        top_panel = QHBoxLayout()
        root_layout.addLayout(top_panel, 0, 0, 1, 4)
        browser_layout = QVBoxLayout()
        top_panel.addLayout(browser_layout, stretch=1)
        gen_layout = QVBoxLayout()
        top_panel.addLayout(gen_layout, stretch=1)
        middle_panel = QHBoxLayout()
        root_layout.addLayout(middle_panel, 1, 0, 1, 4)
        vis_layout = QVBoxLayout()
        middle_panel.addLayout(vis_layout, stretch=1)
        gridspec_kw = {"width_ratios": [1, 4]}
        fig_cur, self.current_ax = plt.subplots(1, 2, figsize=(10, 2.25),
                                                facecolor="#2b2b2b",
                                                gridspec_kw=gridspec_kw)
        fig_cur.subplots_adjust(left=0.05, bottom=0.1, right=0.98, top=0.85)
        vis_layout.addWidget(FigureCanvas(fig_cur))
        fig_gen, self.gen_ax = plt.subplots(1, 2, figsize=(10, 2.25),
                                            facecolor="#2b2b2b",
                                            gridspec_kw=gridspec_kw)
        fig_gen.subplots_adjust(left=0.05, bottom=0.1, right=0.98, top=0.85)
        vis_layout.addWidget(FigureCanvas(fig_gen))
        for ax in self.current_ax.tolist() + self.gen_ax.tolist():
            ax.set_facecolor("#2b2b2b")
            ax.tick_params(colors="#ffffff")
            ax.title.set_color("#ffffff")
            for side in ["top", "right", "bottom", "left"]:
                ax.spines[side].set_color("#999999")
        self.dataset_box = QComboBox()
        self.speaker_box = QComboBox()
        self.utterance_box = QComboBox()
        self.browser_load_button = QPushButton("Load")
        self.random_dataset_button = QPushButton("Random Dataset")
        self.random_speaker_button = QPushButton("Random Speaker")
        self.random_utterance_button = QPushButton("Random Utterance")
        self.auto_next_checkbox = QCheckBox("Auto next")
        self.utterance_history = QComboBox()
        self.browser_browse_button = QPushButton("Browse")
        self.browser_browse_button.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        self.record_button = QPushButton("Record")
        self.record_button.setIcon(self.style().standardIcon(QStyle.SP_DialogYesButton))
        self.play_button = QPushButton("Play sample")
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.stop_button = QPushButton("Stop")
        self.stop_button.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.replay_wav_button = QPushButton("Replay Clone")
        self.replay_wav_button.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        self.export_wav_button = QPushButton("Download")
        self.export_wav_button.setIcon(self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self.encoder_box = QComboBox()
        self.synthesizer_box = QComboBox()
        self.vocoder_box = QComboBox()
        self.audio_out_devices_cb = QComboBox()
        self.waves_cb = QComboBox()
        self.waves_cb_model = QStringListModel()
        self.waves_cb.setModel(self.waves_cb_model)
        self.text_prompt = QPlainTextEdit(default_text)
        gen_layout.addWidget(self.text_prompt, stretch=1)
        self.generate_button = QPushButton("Generate Audio")
        self.generate_button.setIcon(self.style().standardIcon(QStyle.SP_MediaVolume))
        gen_layout.addWidget(self.generate_button)
        self.synthesize_button = QPushButton("Synthesize only")
        self.synthesize_button.hide()
        self.vocode_button = QPushButton("Vocode only")
        self.vocode_button.hide()
        self.clear_button = QPushButton("Clear")
        self.clear_button.hide()
        self.save_button = QPushButton("Save")
        self.save_button.hide()
        self.loading_bar = QProgressBar()
        gen_layout.addWidget(self.loading_bar)
        self.log_window = QLabel()
        self.log_window.setAlignment(Qt.AlignBottom | Qt.AlignLeft)
        gen_layout.addWidget(self.log_window)
        self.logs = []
        gen_layout.addStretch()
        max_size = QDesktopWidget().availableGeometry(self).size() * 0.8
        self.resize(max_size)
        self.browser_load_button.hide()
        self.synthesizer_box.hide()
        self.audio_out_devices_cb.hide()
        self.waves_cb.hide()
        button_grid = QGridLayout()
        button_grid.addWidget(self.browser_browse_button, 0, 0)
        button_grid.addWidget(self.record_button, 0, 1)
        button_grid.addWidget(self.play_button, 1, 0)
        button_grid.addWidget(self.stop_button, 1, 1)
        button_grid.addWidget(self.replay_wav_button, 1, 2)
        button_grid.addWidget(self.export_wav_button, 0, 2)
        browser_layout.addStretch()
        browser_layout.addLayout(button_grid)
        browser_layout.addStretch()
        self.reset_interface()
        self.show()
        

    def start(self):
        self.app.exec_()
