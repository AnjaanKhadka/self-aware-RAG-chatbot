# Self-Aware RAG Chatbot

This is a simple implementation of RAG chatbot that is aware of its own contents and can decide when to use them.

Features:

- Ability to make simple human-like conversations.
- Ability to use RAG to answer questions when feasible.

## Getting Started

### Setup via git

1. Clone the repository:

```bash
git clone https://github.com/anjankhadka/self-aware-chatbot.git
```

2. Navigate to the project directory:

```bash 
cd self-aware-chatbot
```
3. Install uv package manager (skip if already installed):

```bash 
pip install uv 
```
or 
```bash 
curl -LsSf https://astral.sh/uv/install.sh | sh
```

4. Install dependencies:

```bash
uv sync 
```

5. Set up the environment variables:
```bash
touch .env
```
Add the following lines to the `.env` file:
```
GOOGLE_API_KEY=your_google_api_key
```

You can use free tier API key from Google Cloud Platform. 
You can get one from [here](https://ai.google.dev/gemini-api/docs/api-key).

### Setup via DockerHub

1. Pull the Docker image:

```bash
docker pull anjankhadka/self-aware-chatbot
```

2. Run the Docker container:
```bash
docker run -d --env-file .env -p 8501:8501 anjankhadka/self-aware-chatbot
```

## Usage

### Via code cloned from git

1. Start the BE

```bash
uv run -m app.main
```

2. Start the FE
```bash
uv run -m ui.main
```

Access the chatbot at [`http://localhost:8501`](http://localhost:8501).

### Via DockerHub

If you are using DockerHub, you can access the chatbot at [`http://localhost:8501`](http://localhost:8501).

[streamlit-main-2026-05-31-22-10-31.webm](https://github.com/user-attachments/assets/62a1b1c0-6cd3-4e09-8f3a-3361c7ae7b1f)
