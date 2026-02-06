# Singapore Transport Query Agent 

A conversational AI agent for querying Singapore's public transport system using **LangGraph** with explicit graph architecture and real-time **LTA DataMall APIs**.

## Overview

This project implements a transport query agent that can answer questions about:
-  Real-time bus arrivals at any bus stop
-  Bus route information and operating hours
-  Bus stop search by location name
-  Weather conditions and transport impact
-  Traffic conditions from speed band data
-  Public holiday and weekend schedules

## Architecture

### LangGraph with Explicit Nodes & Edges

```
                    ┌─────────────┐
                    │   START     │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
            ┌──────▶│    agent    │◀──────┐
            │       │  (LLM node) │       │
            │       └──────┬──────┘       │
            │              │              │
            │     should_continue?        │
            │        /        \           │
            │       /          \          │
            │   "tools"       "end"       │
            │     │              │        │
            │     ▼              ▼        │
            │ ┌─────────┐   ┌────────┐    │
            └─│  tools  │   │  END   │    │
              │(execute)│   └────────┘    │
              └────┬────┘                 │
                   │                      │
                   └──────────────────────┘
```

### Tech Stack

| Component | Technology | Description |
|-----------|------------|-------------|
| **Graph Framework** | LangGraph `StateGraph` | Explicit nodes, edges, conditional routing |
| **LLM** | Groq (llama-3.3-70b-versatile) | Free tier, fast inference |
| **State Management** | `TypedDict` with `Annotated` | Message accumulation pattern |
| **Tool Execution** | `ToolNode` | Built-in LangGraph tool runner |
| **Memory** | `MemorySaver` | Conversation persistence per thread |

## Data Sources

### Real-Time APIs
- **LTA DataMall v3** - Live bus arrival times
- **data.gov.sg Weather API** - Current weather conditions and forecasts

### Static Data Files (from LTA DataMall)
- `BusStops/BusStops.json` - All bus stop locations and codes
- `BusRoutes/BusRoutes.json` - Bus service routes and schedules
- `TrafficSpeedBands/TrafficSpeedBands.json` - Road traffic conditions

## Tools

| Tool | Description |
|------|-------------|
| `get_bus_arrivals` | Get real-time bus arrivals for a specific bus stop code |
| `get_bus_routes` | Get route information including stops and operating hours |
| `search_bus_stop` | Search for bus stops by name or road |
| `check_weather` | Get current weather and transport impact assessment |
| `get_traffic_conditions` | Get traffic status from speed band data |
| `check_special_events` | Check for public holidays and schedule modifications |

## Setup

### Prerequisites
- Python 3.9+
- Groq API key (free from [console.groq.com](https://console.groq.com))
- LTA DataMall API key (optional - default key provided)

### Installation

```bash
pip install requests python-dotenv pydantic langgraph langchain-groq langchain-core
```

### Environment Variables

```bash
export GROQ_API_KEY="your-groq-api-key"
export LTA_API_KEY="your-lta-api-key"  # Optional
```

## Usage

### Running the Notebook

1. Open `transport_query_agent.ipynb` in Jupyter/VS Code
2. Run all cells sequentially
3. The multi-user simulation will process 10 diverse queries

### Programmatic Usage

```python
# Query the agent
result = query_agent("When is the next bus at Orchard Road?")

print(result['response'])      # Agent's natural language response
print(result['tools_used'])    # Tools invoked during processing
```

## Multi-User Simulation

The notebook includes simulation of 10 diverse user personas:

| User | Scenario | Query Type |
|------|----------|------------|
| Alice Chen | Morning peak hour commute | Real-time arrivals |
| Rajesh Kumar | Airport transfer | Route planning |
| Sophie Tan | Bad weather navigation | Weather impact |
| Muhammad Hassan | Evening leisure | Route information |
| Emily Wong | Late night return | Last bus timing |
| Priya Patel | Public holiday | Schedule changes |
| David Lee | Heavy traffic | Traffic conditions |
| Fatima Al-Rashid | First-time user | Guided assistance |
| Geok Heng Lim | Senior citizen | Detailed routes |
| Jessica Brown | Specific stop query | Arrivals lookup |

NOTE : I couldn't process all the queries due to quota restrictions of the llm. Some queries may not work as expected.

## Workflow Design Decisions

### Why LangGraph with Explicit Nodes & Edges?

1. **Transparency**: Using `StateGraph` with explicit `add_node()` and `add_edge()` calls makes the agent's decision flow visible and debuggable, unlike black-box agent implementations.

2. **ReAct Pattern**: The graph implements the Reasoning + Acting (ReAct) pattern:
   - **Agent Node**: LLM reasons about the query and decides which tool(s) to call
   - **Tools Node**: Executes the selected tools and returns results
   - **Loop Back**: Results feed back to agent for further reasoning or final response

3. **Conditional Routing**: The `should_continue` function implements explicit control flow - routing to tools when needed, or ending when the LLM has a complete answer.

4. **State Accumulation**: Using `Annotated[List[BaseMessage], operator.add]` ensures all messages (user, AI, tool results) accumulate properly for context.

5. **Memory Persistence**: `MemorySaver` checkpointer enables conversation history per user thread, supporting multi-turn interactions.

### Why Groq?

- **Free Tier**: No cost for development and testing
- **Fast Inference**: Sub-second response times
- **Llama 3.3 70B**: High-quality open model with excellent tool-calling capabilities


## GCP VM Deployment Approach

### Step 1: Containerize the Agent

Package the LangGraph agent into a Docker container:

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY transport_query_agent.py .
COPY BusStops/ ./BusStops/
COPY BusRoutes/ ./BusRoutes/
COPY TrafficSpeedBands/ ./TrafficSpeedBands/

# Expose port
EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Step 2: Wrap Agent in FastAPI

Create an API layer around the LangGraph agent:

```python
# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
# Import the compiled agent from notebook code

app = FastAPI(title="Singapore Transport Query Agent")

class QueryRequest(BaseModel):
    query: str
    user_id: str = "default"

class QueryResponse(BaseModel):
    response: str
    tools_used: list[str]
    timestamp: str

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        result = query_agent(request.query, thread_id=request.user_id)
        return QueryResponse(
            response=result["response"],
            tools_used=result["tools_used"],
            timestamp=result["timestamp"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
```

### Step 3: Deploy on GCP

#### Option A: Cloud Run (Serverless) 

Cloud Run is serverless - no VM management, auto-scales to zero, pay only for requests.

```bash
# 1. Build and push Docker image to Google Container Registry
gcloud builds submit --tag gcr.io/[PROJECT_ID]/transport-agent

# 2. Deploy to Cloud Run (one command!)
gcloud run deploy transport-agent \
    --image gcr.io/[PROJECT_ID]/transport-agent:latest \
    --platform managed \
    --region asia-southeast1 \
    --allow-unauthenticated \
    --set-env-vars GROQ_API_KEY="xxx",LTA_API_KEY="xxx"
```

That's it! Cloud Run automatically provides:
-  HTTPS endpoint
-  Auto-scaling (including scale to zero)
-  Load balancing
-  No firewall configuration needed




