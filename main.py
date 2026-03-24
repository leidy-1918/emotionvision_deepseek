"""
Aplicación de Detección de Emociones Faciales
---------------------------------------------
Esta aplicación permite cargar una imagen, detectar rostros y analizar las emociones
utilizando DeepFace. Muestra la imagen procesada con un bounding box y los resultados
del análisis emocional.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2
import numpy as np
from deepface import DeepFace
import os
import threading
from pathlib import Path

# Mapeo de emociones de inglés a español
EMOCIONES_ESPANOL = {
    'angry': 'Enojado/a',
    'disgust': 'Disgustado/a',
    'fear': 'Miedo',
    'happy': 'Feliz',
    'sad': 'Triste',
    'surprise': 'Sorpresa',
    'neutral': 'Neutral'
}

class EmotionDetectionApp:
    """
    Clase principal de la aplicación de detección de emociones faciales.
    Maneja la interfaz gráfica y la lógica de procesamiento de imágenes.
    """
    
    def __init__(self, root):
        """
        Inicializa la aplicación con la ventana principal.
        
        Args:
            root: Ventana principal de Tkinter
        """
        self.root = root
        self.root.title("EmotionVision - Analizador de Emociones Faciales")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        # Variables para almacenar la imagen actual
        self.current_image_path = None
        self.current_image_pil = None
        self.processed_image = None
        self.photo_image = None  # Referencia para evitar garbage collection
        
        # Configurar estilos y fuentes
        self.setup_styles()
        
        # Crear la interfaz
        self.create_widgets()
        
        # Centrar la ventana en la pantalla
        self.center_window()
        
    def setup_styles(self):
        """Configura los estilos, fuentes y colores de la aplicación."""
        # Fuentes personalizadas
        self.title_font = tkfont.Font(family="Segoe UI", size=24, weight="bold")
        self.subtitle_font = tkfont.Font(family="Segoe UI", size=14)
        self.button_font = tkfont.Font(family="Segoe UI", size=12, weight="bold")
        self.result_font = tkfont.Font(family="Segoe UI", size=12)
        self.analysis_font = tkfont.Font(family="Consolas", size=11)
        
        # Paleta de colores
        self.colors = {
            'bg': '#2c3e50',
            'secondary_bg': '#34495e',
            'accent': '#e74c3c',
            'success': '#27ae60',
            'warning': '#f39c12',
            'text': '#ecf0f1',
            'text_secondary': '#bdc3c7',
            'button': '#3498db',
            'button_hover': '#2980b9'
        }
        
    def center_window(self):
        """Centra la ventana en la pantalla."""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
        
    def create_widgets(self):
        """Crea y organiza todos los widgets de la interfaz."""
        # Frame principal
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Título
        title_label = tk.Label(
            main_frame,
            text="🎭 EmotionVision",
            font=self.title_font,
            bg=self.colors['bg'],
            fg=self.colors['text']
        )
        title_label.pack(pady=(0, 5))
        
        # Subtítulo
        subtitle_label = tk.Label(
            main_frame,
            text="Analizador de Emociones Faciales con Deep Learning",
            font=self.subtitle_font,
            bg=self.colors['bg'],
            fg=self.colors['text_secondary']
        )
        subtitle_label.pack(pady=(0, 20))
        
        # Frame para contenido principal (imagen + resultados)
        content_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Frame izquierdo - Área de imagen
        self.image_frame = tk.Frame(
            content_frame,
            bg=self.colors['secondary_bg'],
            relief=tk.RIDGE,
            bd=2
        )
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Canvas para mostrar la imagen
        self.canvas = tk.Canvas(
            self.image_frame,
            bg=self.colors['secondary_bg'],
            highlightthickness=0,
            width=600,
            height=500
        )
        self.canvas.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Label de placeholder
        self.placeholder_label = tk.Label(
            self.canvas,
            text="📷\n\nNo hay imagen cargada\n\nHaz clic en 'Cargar Foto' para comenzar",
            font=self.subtitle_font,
            bg=self.colors['secondary_bg'],
            fg=self.colors['text_secondary'],
            justify=tk.CENTER
        )
        self.placeholder_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        
        # Frame derecho - Resultados
        self.results_frame = tk.Frame(
            content_frame,
            bg=self.colors['secondary_bg'],
            relief=tk.RIDGE,
            bd=2,
            width=350
        )
        self.results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        self.results_frame.pack_propagate(False)
        
        # Título de resultados
        results_title = tk.Label(
            self.results_frame,
            text="📊 Resultados del Análisis",
            font=self.subtitle_font,
            bg=self.colors['secondary_bg'],
            fg=self.colors['text']
        )
        results_title.pack(pady=(20, 15))
        
        # Frame para emoción dominante
        dominant_frame = tk.Frame(self.results_frame, bg=self.colors['secondary_bg'])
        dominant_frame.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(
            dominant_frame,
            text="Emoción Dominante:",
            font=self.result_font,
            bg=self.colors['secondary_bg'],
            fg=self.colors['text_secondary']
        ).pack()
        
        self.dominant_emotion_label = tk.Label(
            dominant_frame,
            text="---",
            font=self.title_font,
            bg=self.colors['secondary_bg'],
            fg=self.colors['accent']
        )
        self.dominant_emotion_label.pack(pady=5)
        
        # Separador
        separator = ttk.Separator(self.results_frame, orient='horizontal')
        separator.pack(fill=tk.X, padx=20, pady=10)
        
        # Frame para detalles de emociones
        tk.Label(
            self.results_frame,
            text="Detalle de Emociones:",
            font=self.result_font,
            bg=self.colors['secondary_bg'],
            fg=self.colors['text_secondary']
        ).pack(pady=(10, 5))
        
        # Frame con scroll para las emociones
        emotions_scroll_frame = tk.Frame(self.results_frame, bg=self.colors['secondary_bg'])
        emotions_scroll_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)
        
        # Canvas con scrollbar para mostrar todas las emociones
        self.emotions_canvas = tk.Canvas(
            emotions_scroll_frame,
            bg=self.colors['secondary_bg'],
            highlightthickness=0
        )
        scrollbar = ttk.Scrollbar(
            emotions_scroll_frame,
            orient="vertical",
            command=self.emotions_canvas.yview
        )
        self.emotions_canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.emotions_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.emotions_inner_frame = tk.Frame(
            self.emotions_canvas,
            bg=self.colors['secondary_bg']
        )
        self.emotions_canvas.create_window(
            (0, 0),
            window=self.emotions_inner_frame,
            anchor="nw"
        )
        
        self.emotions_inner_frame.bind(
            "<Configure>",
            lambda e: self.emotions_canvas.configure(scrollregion=self.emotions_canvas.bbox("all"))
        )
        
        # Frame para botones
        button_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        button_frame.pack(pady=20)
        
        # Botón cargar foto
        self.load_button = tk.Button(
            button_frame,
            text="📁 Cargar Foto",
            font=self.button_font,
            bg=self.colors['button'],
            fg=self.colors['text'],
            padx=20,
            pady=10,
            command=self.load_image,
            cursor="hand2",
            relief=tk.FLAT
        )
        self.load_button.pack(side=tk.LEFT, padx=10)
        
        # Botón analizar
        self.analyze_button = tk.Button(
            button_frame,
            text="🔍 Analizar Emociones",
            font=self.button_font,
            bg=self.colors['success'],
            fg=self.colors['text'],
            padx=20,
            pady=10,
            command=self.analyze_image,
            cursor="hand2",
            relief=tk.FLAT,
            state=tk.DISABLED
        )
        self.analyze_button.pack(side=tk.LEFT, padx=10)
        
        # Label de estado
        self.status_label = tk.Label(
            main_frame,
            text="✅ Listo",
            font=self.result_font,
            bg=self.colors['bg'],
            fg=self.colors['text_secondary']
        )
        self.status_label.pack(pady=10)
        
        # Bind hover effects
        self.bind_hover_effects()
        
    def bind_hover_effects(self):
        """Añade efectos hover a los botones."""
        def on_enter(e, button, color):
            button['bg'] = color
            
        def on_leave(e, button, color):
            button['bg'] = color
            
        self.load_button.bind(
            "<Enter>",
            lambda e: on_enter(e, self.load_button, self.colors['button_hover'])
        )
        self.load_button.bind(
            "<Leave>",
            lambda e: on_leave(e, self.load_button, self.colors['button'])
        )
        
        self.analyze_button.bind(
            "<Enter>",
            lambda e: on_enter(e, self.analyze_button, '#229954')
        )
        self.analyze_button.bind(
            "<Leave>",
            lambda e: on_leave(e, self.analyze_button, self.colors['success'])
        )
        
    def load_image(self):
        """
        Abre un diálogo para seleccionar una imagen y la carga en la interfaz.
        """
        file_path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("Todos los archivos", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Cargar imagen con PIL
                self.current_image_pil = Image.open(file_path)
                self.current_image_path = file_path
                
                # Mostrar imagen en el canvas
                self.display_image(self.current_image_pil)
                
                # Habilitar botón de análisis
                self.analyze_button.config(state=tk.NORMAL)
                
                # Limpiar resultados anteriores
                self.clear_results()
                
                self.status_label.config(
                    text=f"✅ Imagen cargada: {os.path.basename(file_path)}",
                    fg=self.colors['success']
                )
                
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{str(e)}")
                self.status_label.config(text="❌ Error al cargar la imagen", fg=self.colors['accent'])
                
    def display_image(self, image, processed=False):
        """
        Muestra una imagen en el canvas ajustada al tamaño del canvas.
        
        Args:
            image: Imagen PIL a mostrar
            processed: Si es True, guarda la imagen procesada
        """
        # Ocultar placeholder
        self.placeholder_label.place_forget()
        
        # Obtener dimensiones del canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 600
            canvas_height = 500
        
        # Redimensionar imagen manteniendo aspecto
        img_copy = image.copy()
        img_copy.thumbnail((canvas_width - 20, canvas_height - 20), Image.Resampling.LANCZOS)
        
        # Convertir a PhotoImage
        self.photo_image = ImageTk.PhotoImage(img_copy)
        
        # Limpiar canvas y mostrar imagen
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self.photo_image,
            anchor=tk.CENTER
        )
        
        if processed:
            self.processed_image = image
            
    def clear_results(self):
        """Limpia los resultados mostrados en la interfaz."""
        self.dominant_emotion_label.config(text="---")
        
        # Limpiar frame de emociones
        for widget in self.emotions_inner_frame.winfo_children():
            widget.destroy()
            
    def analyze_image(self):
        """
        Analiza la imagen cargada para detectar rostros y emociones.
        Ejecuta el análisis en un hilo separado para no bloquear la interfaz.
        """
        if not self.current_image_path:
            messagebox.showwarning("Advertencia", "Primero debes cargar una imagen.")
            return
        
        # Deshabilitar botón durante el análisis
        self.analyze_button.config(state=tk.DISABLED, text="⏳ Analizando...")
        self.status_label.config(text="🔄 Analizando imagen...", fg=self.colors['warning'])
        
        # Ejecutar análisis en hilo separado
        thread = threading.Thread(target=self.perform_analysis)
        thread.daemon = True
        thread.start()
        
    def perform_analysis(self):
        """
        Realiza el análisis de emociones usando DeepFace.
        Esta función se ejecuta en un hilo separado.
        """
        try:
            # Cargar imagen con OpenCV para DeepFace
            img_cv = cv2.imread(self.current_image_path)
            if img_cv is None:
                raise ValueError("No se pudo leer la imagen")
            
            # Convertir de BGR a RGB
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            
            # Analizar emociones con DeepFace
            result = DeepFace.analyze(
                img_path=img_cv,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='opencv'
            )
            
            if not result:
                raise ValueError("No se detectó ningún rostro en la imagen")
            
            # DeepFace puede devolver lista o dict dependiendo de la versión
            if isinstance(result, list):
                result = result[0]
            
            # Obtener emociones y confianza
            emotions = result.get('emotion', {})
            dominant_emotion = result.get('dominant_emotion', 'unknown')
            
            # Dibujar bounding box
            region = result.get('region', {})
            if region:
                x = region.get('x', 0)
                y = region.get('y', 0)
                w = region.get('w', 0)
                h = region.get('h', 0)
                
                # Dibujar en la imagen PIL
                img_with_box = self.current_image_pil.copy()
                draw = ImageDraw.Draw(img_with_box)
                
                # Intentar cargar una fuente, usar default si no está disponible
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()
                
                # Dibujar rectángulo
                draw.rectangle([x, y, x + w, y + h], outline='red', width=3)
                
                # Dibujar etiqueta con la emoción dominante en español
                emotion_es = EMOCIONES_ESPANOL.get(dominant_emotion, dominant_emotion)
                draw.rectangle([x, y - 30, x + len(emotion_es) * 12, y], fill='red')
                draw.text((x + 5, y - 28), emotion_es, fill='white', font=font)
                
                # Mostrar imagen procesada
                self.root.after(0, self.display_image, img_with_box, True)
            
            # Actualizar resultados en la interfaz (en el hilo principal)
            self.root.after(0, self.update_results, emotions, dominant_emotion)
            
            self.root.after(0, lambda: self.status_label.config(
                text=f"✅ Análisis completado - Emoción: {EMOCIONES_ESPANOL.get(dominant_emotion, dominant_emotion)}",
                fg=self.colors['success']
            ))
            
        except Exception as e:
            error_msg = str(e)
            self.root.after(0, lambda: messagebox.showerror("Error de análisis", 
                f"No se pudo analizar la imagen:\n{error_msg}"))
            self.root.after(0, lambda: self.status_label.config(
                text="❌ Error en el análisis",
                fg=self.colors['accent']
            ))
            
        finally:
            # Rehabilitar botón
            self.root.after(0, lambda: self.analyze_button.config(
                state=tk.NORMAL,
                text="🔍 Analizar Emociones"
            ))
            
    def update_results(self, emotions, dominant_emotion):
        """
        Actualiza la interfaz con los resultados del análisis.
        
        Args:
            emotions: Diccionario con las emociones y sus porcentajes
            dominant_emotion: Emoción dominante detectada
        """
        # Actualizar emoción dominante
        emotion_es = EMOCIONES_ESPANOL.get(dominant_emotion, dominant_emotion)
        self.dominant_emotion_label.config(text=emotion_es.upper())
        
        # Limpiar frame de emociones
        for widget in self.emotions_inner_frame.winfo_children():
            widget.destroy()
        
        # Crear barras de progreso para cada emoción
        if emotions:
            # Ordenar emociones por porcentaje descendente
            sorted_emotions = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
            
            for emotion_en, confidence in sorted_emotions:
                emotion_es = EMOCIONES_ESPANOL.get(emotion_en, emotion_en)
                
                # Frame para cada emoción
                emotion_frame = tk.Frame(self.emotions_inner_frame, bg=self.colors['secondary_bg'])
                emotion_frame.pack(fill=tk.X, pady=5)
                
                # Label de emoción
                tk.Label(
                    emotion_frame,
                    text=f"{emotion_es}:",
                    font=self.result_font,
                    bg=self.colors['secondary_bg'],
                    fg=self.colors['text'],
                    width=12,
                    anchor=tk.W
                ).pack(side=tk.LEFT)
                
                # Barra de progreso
                progress = ttk.Progressbar(
                    emotion_frame,
                    length=150,
                    mode='determinate',
                    maximum=100
                )
                progress.pack(side=tk.LEFT, padx=5)
                progress['value'] = confidence
                
                # Porcentaje
                tk.Label(
                    emotion_frame,
                    text=f"{confidence:.2f}%",
                    font=self.result_font,
                    bg=self.colors['secondary_bg'],
                    fg=self.colors['text_secondary'],
                    width=8,
                    anchor=tk.W
                ).pack(side=tk.LEFT)
                
        # Scroll al inicio
        self.emotions_canvas.yview_moveto(0)

def main():
    """
    Función principal que inicia la aplicación.
    """
    # Crear ventana principal
    root = tk.Tk()
    
    # Configurar estilo para ttk
    style = ttk.Style()
    style.theme_use('clam')
    style.configure("TProgressbar", thickness=10)
    
    # Crear aplicación
    app = EmotionDetectionApp(root)
    
    # Iniciar loop principal
    root.mainloop()

if __name__ == "__main__":
    main()