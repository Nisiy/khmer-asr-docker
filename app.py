import gradio as gr
import torch
import numpy as np
from scipy.io.wavfile import write
from transformers import VitsModel, AutoTokenizer
import tempfile
import os


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "facebook/mms-tts-khm"


# ==========================================
# LOAD KHMER TTS MODEL
# ==========================================

print("Loading Khmer Text-to-Speech model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = VitsModel.from_pretrained(
    MODEL_NAME
)

model.eval()

print("Khmer TTS model loaded successfully!")


# ==========================================
# TEXT TO SPEECH
# ==========================================

def generate_speech(text):

    if not text or not text.strip():
        raise gr.Error("Please enter some Khmer text.")

    try:
        print("Generating Khmer speech...")

        inputs = tokenizer(
            text.strip(),
            return_tensors="pt"
        )

        with torch.no_grad():
            output = model(**inputs).waveform

        audio = output.squeeze().cpu().numpy()

        # Convert audio to WAV format
        audio = np.clip(audio, -1, 1)
        audio = (audio * 32767).astype(np.int16)

        # Save audio file
        temp_file = tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        )

        temp_file.close()

        write(
            temp_file.name,
            model.config.sampling_rate,
            audio
        )

        print("Speech generated successfully!")

        return temp_file.name

    except Exception as e:

        print("ERROR:", str(e))

        raise gr.Error(
            f"Speech generation failed: {str(e)}"
        )


# ==========================================
# CLEAR FUNCTION
# ==========================================

def clear_all():
    return "", None


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Khmer Text to Speech",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🎙️ Khmer Text-to-Speech

        ### Convert Khmer text into speech.

        សរសេរអត្ថបទជាភាសាខ្មែរ ហើយបង្កើតជាសំឡេង។
        """
    )

    with gr.Row():

        with gr.Column():

            text_input = gr.Textbox(
                label="Enter Khmer Text",
                placeholder="សួស្តី! តើអ្នកសុខសប្បាយជាទេ?",
                lines=6
            )

            with gr.Row():

                generate_button = gr.Button(
                    "🚀 Generate Speech",
                    variant="primary"
                )

                clear_button = gr.Button("Clear")

        with gr.Column():

            audio_output = gr.Audio(
                label="Generated Khmer Speech",
                type="filepath"
            )

    generate_button.click(
        fn=generate_speech,
        inputs=text_input,
        outputs=audio_output
    )

    clear_button.click(
        fn=clear_all,
        inputs=None,
        outputs=[text_input, audio_output]
    )


# ==========================================
# START SERVER
# ==========================================

demo.queue()

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)