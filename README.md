\# Khmer Automatic Speech Recognition (ASR)



\## Project Overview



This project deploys a fine-tuned Khmer Automatic Speech Recognition model using Docker.



It allows users to upload or record Khmer audio and convert speech into text through a Gradio web interface.



\## Model Information



\- Base Model: Qwen3-ASR 0.6B Khmer

\- Base Model: `seanghay/Qwen3-ASR-0.6B-Khmer`

\- Fine-tuning Method: LoRA

\- Checkpoint: 618

\- Framework: PyTorch



\## Technologies



\- Python 3.11

\- Docker

\- PyTorch

\- Hugging Face Transformers

\- PEFT

\- Gradio



\## Project Structure



```text

khmer-asr-docker/

├── app.py

├── Dockerfile

├── requirements.txt

├── .dockerignore

├── .gitignore

└── checkpoint-618/

&#x20;   ├── adapter\_config.json

&#x20;   └── adapter\_model.save

```



\## Docker Deployment



\### Build the Docker image



```bash

docker build -t khmer-asr .

```



\### Run the container



```bash

docker run -d --name khmer-asr-app -p 7860:7860 khmer-asr

```



\### Access the application



Open:



http://localhost:7860



\## Application Features



\- Upload Khmer audio.

\- Record audio using a microphone.

\- Convert Khmer speech into text.

\- Display transcription results.



\## Deployment



The application runs inside a Docker container using a Python 3.11 environment.



The base model is downloaded from Hugging Face when the application starts, while the fine-tuned LoRA adapter is included in the project.

