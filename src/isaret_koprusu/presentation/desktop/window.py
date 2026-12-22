"""Tkinter adapter: widgets and presentation only; no camera/model implementation."""

import tkinter as tk
from queue import Empty, SimpleQueue
from tkinter import ttk

from PIL import Image, ImageTk

from ...application.services import AppServices
from ...domain.entities import Prediction


class DesktopWindow:
    def __init__(self, root, services: AppServices):
        self.root = root
        self.services = services
        self.session = services.session
        self.notifications = SimpleQueue()
        self.photo = None
        self.has_model = services.model_available
        self._closed = False
        root.title("İşaret Köprüsü • Yerel prototip")
        root.geometry("1120x830")
        root.minsize(940, 740)
        root.configure(bg="#101b29")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 11), padding=10)
        style.configure("Accent.TButton", background="#5ce0c3", foreground="#101b29")
        tk.Label(
            root, text="İŞARET KÖPRÜSÜ", font=("Segoe UI", 23, "bold"), fg="#eaf2ff", bg="#101b29"
        ).pack(anchor="w", padx=28, pady=(24, 4))
        tk.Label(
            root,
            text="İşaret → metin → ses   /   Cihazında çalışır",
            font=("Segoe UI", 11),
            fg="#a3b6ce",
            bg="#101b29",
        ).pack(anchor="w", padx=30)
        body = tk.Frame(root, bg="#101b29")
        body.pack(fill="both", expand=True, padx=28, pady=(16, 10))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.preview = tk.Label(
            body,
            text="Kamera kapalı\n\nBaşlamak için “Kamerayı aç” düğmesine bas.\nGörüntü kaydedilmez ve dışarı gönderilmez.",
            bg="#18293b",
            fg="#b8c9dc",
            font=("Segoe UI", 13),
            width=62,
        )
        self.preview.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        side = tk.Frame(body, bg="#18293b", width=285)
        side.grid(row=0, column=1, sticky="ns")
        tk.Label(
            side, text="TANIMA SONUCU", font=("Segoe UI", 11, "bold"), fg="#5ce0c3", bg="#18293b"
        ).pack(anchor="w", padx=20, pady=(22, 12))
        self.result = tk.StringVar(value="Henüz sonuç yok")
        tk.Label(
            side,
            textvariable=self.result,
            font=("Segoe UI", 22, "bold"),
            wraplength=245,
            fg="white",
            bg="#18293b",
        ).pack(anchor="w", padx=20)
        self.score = tk.StringVar(value="")
        tk.Label(side, textvariable=self.score, fg="#b8c9dc", bg="#18293b", wraplength=245).pack(
            anchor="w", padx=20, pady=12
        )
        model_message = (
            "Model dosyası mevcut; açılışta doğrulanacak."
            if self.has_model
            else "TİD modeli henüz eğitilmedi.\nKamera ve nokta takibi kullanılabilir; kelime tahmini kapalı."
        )
        tk.Label(
            side,
            text=model_message,
            justify="left",
            wraplength=245,
            font=("Segoe UI", 11),
            fg="#f2cb85",
            bg="#18293b",
        ).pack(anchor="w", padx=20, pady=20)
        tk.Label(
            side,
            text="NASIL KULLANILIR?\n\n1  Ellerin ve omuzların görünsün.\n2  İşareti başlat, tek işaret yap.\n3  Bitir ve sonucu incele.\n\nİlk sürüm ayrı işaretler içindir.\nCümle çevirisi yapmaz.",
            justify="left",
            wraplength=245,
            fg="#b8c9dc",
            bg="#18293b",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=20, pady=15)
        buttons = tk.Frame(root, bg="#101b29")
        buttons.pack(fill="x", padx=28)
        self.camera_button = ttk.Button(
            buttons, text="Kamerayı aç", style="Accent.TButton", command=self.start_camera
        )
        self.camera_button.pack(side="left", padx=(0, 8))
        self.begin_button = ttk.Button(
            buttons, text="İşareti başlat", command=lambda: self.command("begin"), state="disabled"
        )
        self.begin_button.pack(side="left", padx=4)
        self.finish_button = ttk.Button(
            buttons, text="Bitir / tanı", command=lambda: self.command("finish"), state="disabled"
        )
        self.finish_button.pack(side="left", padx=4)
        self.add_button = ttk.Button(
            buttons, text="Metne ekle", command=self.append_result, state="disabled"
        )
        self.add_button.pack(side="left", padx=4)
        ttk.Button(buttons, text="Kamerayı kapat", command=self.stop_camera).pack(side="right")
        composer = tk.Frame(root, bg="#101b29")
        composer.pack(fill="x", padx=28, pady=(12, 0))
        tk.Label(
            composer,
            text="METİN • Tanınan kelimeyi onayla, metni düzenle ve seslendir",
            fg="#b8c9dc",
            bg="#101b29",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 5))
        self.composer = tk.Text(
            composer,
            height=2,
            wrap="word",
            font=("Segoe UI", 14),
            bg="#18293b",
            fg="white",
            insertbackground="#5ce0c3",
            relief="flat",
            padx=12,
            pady=8,
            undo=True,
        )
        self.composer.pack(fill="x")
        self.composer.bind("<<Modified>>", self.text_changed)
        actions = tk.Frame(composer, bg="#101b29")
        actions.pack(fill="x", pady=(6, 0))
        self.speak_button = ttk.Button(
            actions,
            text="Metni seslendir",
            command=self.speak,
            state="disabled",
            style="Accent.TButton",
        )
        self.speak_button.pack(side="left", padx=(0, 6))
        ttk.Button(actions, text="Kopyala", command=self.copy_text).pack(side="left", padx=4)
        ttk.Button(actions, text="Son kelimeyi sil", command=self.remove_last_word).pack(
            side="left", padx=4
        )
        ttk.Button(
            actions, text="Metni temizle", command=lambda: self.composer.delete("1.0", "end")
        ).pack(side="right")
        self.status = tk.StringVar(value="Hazır • Kamera kapalı • Kayıt yok • Bulut servisi yok")
        tk.Label(
            root,
            textvariable=self.status,
            fg="#a3b6ce",
            bg="#101b29",
            font=("Segoe UI", 10),
            anchor="w",
            wraplength=1030,
        ).pack(fill="x", padx=28, pady=(14, 18))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_id = self.root.after(60, self.poll)

    @property
    def result_text(self):
        return self.services.composition.pending_word

    @result_text.setter
    def result_text(self, value):
        self.services.composition.pending_word = value

    def start_camera(self):
        if self.session.start():
            self.status.set("Nokta modelleri ve kamera açılıyor…")
            self.camera_button.configure(state="disabled")

    def command(self, command):
        if command == "begin" and self.session.begin():
            self.begin_button.configure(state="disabled")
            self.finish_button.configure(state="normal")
            self.add_button.configure(state="disabled")
            self.result_text = ""
            self.result.set("İşaret bekleniyor…")
        elif command == "finish":
            self.session.finish()
            self.finish_button.configure(state="disabled")

    def stop_camera(self):
        self.session.stop()
        self.begin_button.configure(state="disabled")
        self.finish_button.configure(state="disabled")
        self.status.set(
            "Kamera kapatılıyor…" if self.session.running else "Kamera kapalı • Kayıt yok"
        )

    def text_changed(self, event=None):
        if self.composer.edit_modified():
            has_text = bool(self.composer.get("1.0", "end-1c").strip())
            self.speak_button.configure(state="normal" if has_text else "disabled")
            self.composer.edit_modified(False)

    def _sync_document(self):
        self.services.composition.replace(self.composer.get("1.0", "end-1c"))

    def _show_document(self, text):
        self.composer.delete("1.0", "end")
        self.composer.insert("1.0", text)
        self.composer.see("end")

    def append_result(self):
        if self.result_text:
            self._sync_document()
            self._show_document(self.services.composition.accept())
            self.add_button.configure(state="disabled")
            self.status.set("Kelime metne eklendi. Metni düzenleyebilir veya seslendirebilirsin.")

    def copy_text(self):
        text = self.composer.get("1.0", "end-1c")
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status.set("Metin panoya kopyalandı.")

    def remove_last_word(self):
        self._sync_document()
        self._show_document(self.services.composition.remove_last())

    def speak(self):
        text = self.composer.get("1.0", "end-1c")
        if self.services.speech.execute(text, self.notifications.put):
            self.status.set("Metin cihazında seslendiriliyor…")

    def _show_prediction(self, prediction: Prediction):
        self.services.composition.offer(prediction)
        self.result.set(prediction.label or "Tekrar dene")
        self.score.set(
            f"Model skoru: {prediction.score:.0%}\nKalibre edilmiş olasılık değildir."
            if prediction.label
            else ""
        )
        self.status.set(prediction.message)
        self.begin_button.configure(state="normal")
        self.finish_button.configure(state="disabled")
        self.add_button.configure(state="normal" if prediction.label else "disabled")

    def poll(self):
        if self._closed:
            return
        while True:
            try:
                self.status.set(self.notifications.get_nowait())
            except Empty:
                break
        for event in self.session.drain_events():
            if event.kind == "ready" and not self.session.stop_requested:
                self.status.set("Kamera açık • Yerel nokta takibi çalışıyor • Kayıt yok")
                self.begin_button.configure(state="normal" if event.value else "disabled")
            elif event.kind in ("status", "error"):
                self.status.set(event.value)
            elif event.kind == "prediction" and not self.session.stop_requested:
                self._show_prediction(event.value)
            elif event.kind == "stopped":
                self.camera_button.configure(state="normal")
                self.begin_button.configure(state="disabled")
                self.finish_button.configure(state="disabled")
                self.preview.configure(image="", text="Kamera kapalı\nGörüntü kaydı tutulmadı.")
                self.photo = None
                if self.session.stop_requested:
                    self.status.set("Kamera kapalı • Kayıt yok")
        frame = self.session.take_preview()
        if frame is not None and not self.session.stop_requested:
            image = Image.fromarray(frame)
            image.thumbnail(
                (max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height()))
            )
            self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo, text="")
        self._poll_id = self.root.after(60, self.poll)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.session.stop()
        self.root.after_cancel(self._poll_id)
        self.root.destroy()
