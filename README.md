# Multi-Agent Chat System

## A minimal LangGraph implementation featuring

- General-purpose chat
- Specialized agents
- Intelligent supervisor for request routing

## Key Features

- Ollama integration (configurable model via environment variables)
- OpenAI integration (configurable model via environment variables)
- Ready for `langgraph dev`

## Setup Instructions

1. Copy the environment file:

```
cp .env.sample .env
```

2. Install [Ollama](https://github.com/ollama/ollama) and download the model (default: `gpt-oss:20b`):

```
ollama pull gpt-oss:20b
```

or use `OPENAI_API_KEY` via environment variables.

3. Create and activate a virtual environment:

```
cd /project/directory/path
python -m venv .venv && source .venv/bin/activate
```

4. Install dependencies:

```
pip install -r requirements.txt
```

5. Start the development server:

```
langgraph dev
```
