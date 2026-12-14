import gradio as gr
import torch

from peft import PeftModel
from qwen_asr import Qwen3ASRModel


# ==========================================
# CONFIGURATION
# ==========================================

BASE_MODEL = "seanghay/Qwen3-ASR-0.6B-Khmer"
ADAPTER_PATH = "/app/checkpoint-618"


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading Khmer ASR model...")

asr = Qwen3ASRModel.from_pretrained(
    BASE_MODEL,
    dtype=torch.float32,
    device_map="cpu",
    max_inference_batch_size=1,
    max_new_tokens=256,
)

print("Loading fine-tuned LoRA adapter...")

asr.model = PeftModel.from_pretrained(
    asr.model,
    ADAPTER_PATH
)

asr.model.eval()

print("Khmer ASR model loaded successfully!")


# ==========================================
# SPEECH TO TEXT
# ==========================================

def transcribe(audio):

    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    try:
        print("Processing audio...")

        results = asr.transcribe(audio=audio)

        if not results:
            return "No transcription found."

        text = results[0].text

        print("Transcription:", text)

        return text

    except Exception as e:
        print("ERROR:", str(e))

        raise gr.Error(f"Transcription failed: {str(e)}")


# ==========================================
# CLEAR FUNCTION
# ==========================================

def clear_all():
    return None, ""


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Spark TTS Khmer Fine-tuning",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🎙️ Spark TTS Khmer Fine-tuning

        ### Khmer Speech Recognition

        Upload or record Khmer audio and convert it into text.

        បញ្ចូលសំឡេងជាភាសាខ្មែរ ដើម្បីបម្លែងទៅជាអត្ថបទ។
        """
    )

    with gr.Row():

        with gr.Column():

            audio_input = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",
                label="Upload or Record Khmer Audio"
            )

            with gr.Row():

                transcribe_button = gr.Button(
                    "🚀 Transcribe",
                    variant="primary"
                )

                clear_button = gr.Button("Clear")

        with gr.Column():

            text_output = gr.Textbox(
                label="Transcription Result",
                placeholder="Your Khmer transcription will appear here...",
                lines=10
            )

    transcribe_button.click(
        fn=transcribe,
        inputs=audio_input,
        outputs=text_output
    )

    clear_button.click(
        fn=clear_all,
        inputs=None,
        outputs=[audio_input, text_output]
    )


# ==========================================
# START SERVER
# ==========================================

demo.queue()

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)