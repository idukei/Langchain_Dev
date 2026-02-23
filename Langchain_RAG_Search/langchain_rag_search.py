#!/usr/bin/env python3
"""
Sistema Multi-Agente para Bug Bounty/Auditoría de Seguridad
Usa LangGraph + Fireworks.ai + RAG + Tavily + Persistencia
"""

import os
from typing import Annotated, Literal, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_fireworks import ChatFireworks, FireworksEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from tavily import TavilyClient

# ============================================================================
# CONFIGURACIÓN DE API KEYS
# ============================================================================
# Obtén tu API key de Fireworks: https://fireworks.ai/api-keys
# Obtén tu API key de Tavily: https://tavily.com (gratis hasta 1000 requests/mes)
os.environ["FIREWORKS_API_KEY"] = "fw_3abcd..."  # ⚠️ REEMPLAZAR con tu key
os.environ["TAVILY_API_KEY"] = "tvly-xyz..."     # ⚠️ REEMPLAZAR con tu key

# ============================================================================
# ESTADO DEL GRAFO
# ============================================================================
class AgentState(TypedDict):
    """Estado compartido entre todos los nodos del grafo."""
    messages: Annotated[list[BaseMessage], add_messages]
    current_agent: str  # Tracking del agente activo
    findings: list[dict]  # Hallazgos de vulnerabilidades

# ============================================================================
# CONFIGURACIÓN DEL PIPELINE RAG
# ============================================================================
def setup_rag_pipeline(docs_path: str = "./docs_auditoria"):
    """
    Configura el pipeline RAG para búsqueda en documentación/código.
    
    Args:
        docs_path: Directorio con archivos de código/documentación
    
    Returns:
        Retriever configurado para búsqueda semántica
    """
    print(f"📚 Cargando documentos desde: {docs_path}")
    
    # Crear directorio de ejemplo si no existe
    if not os.path.exists(docs_path):
        os.makedirs(docs_path, exist_ok=True)
        # Crear archivo de ejemplo
        with open(f"{docs_path}/ejemplo_vulnerabilidad.py", "w", encoding="utf-8") as f:
            f.write("""
# Ejemplo de código vulnerable
def login(username, password):
    query = f"SELECT * FROM users WHERE username='{username}' AND password='{password}'"
    # Vulnerabilidad: SQL Injection
    cursor.execute(query)
    return cursor.fetchone()

def upload_file(file):
    # Vulnerabilidad: No valida tipo de archivo
    filename = file.filename
    file.save(f"/uploads/{filename}")
    return "Archivo guardado"
""")
        print(f"✓ Creado directorio de ejemplo con código vulnerable")
    
    try:
        # Cargar múltiples tipos de archivo
        loader = DirectoryLoader(
            docs_path,
            glob="**/*.{py,sol,md,txt,js}",
            loader_cls=TextLoader,
            show_progress=False,
            silent_errors=True
        )
        docs = loader.load()
        
        if not docs:
            print(f"⚠️ No se encontraron documentos en {docs_path}")
            # Crear documento dummy para evitar errores
            from langchain_core.documents import Document
            docs = [Document(
                page_content="Documento de ejemplo para análisis de seguridad.",
                metadata={"source": "ejemplo.txt"}
            )]
        
        print(f"✓ Cargados {len(docs)} documentos")
        
        # Chunking optimizado para código
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300,
            separators=["\n\nclass ", "\n\ndef ", "\n\n", "\n", " ", ""]
        )
        splits = splitter.split_documents(docs)
        print(f"✓ Divididos en {len(splits)} chunks")
        
        # Embeddings de Fireworks
        embeddings = FireworksEmbeddings(
            model="nomic-ai/nomic-embed-text-v1.5"
        )
        
        # Crear vectorstore
        vectorstore = FAISS.from_documents(splits, embeddings)
        print("✓ Vectorstore creado exitosamente")
        
        return vectorstore.as_retriever(
            search_type="mmr",  # Máxima relevancia marginal
            search_kwargs={"k": 4, "fetch_k": 15}
        )
    
    except Exception as e:
        print(f"❌ Error al configurar RAG: {e}")
        raise

# Inicializar retriever global
print("🔧 Inicializando sistema RAG...")
retriever = setup_rag_pipeline()

# ============================================================================
# HERRAMIENTAS (TOOLS)
# ============================================================================
@tool
def analyze_code_vulnerabilities(query: str) -> str:
    """Analiza vulnerabilidades en código/documentación cargada usando RAG.
    Ideal para: análisis estático, búsqueda de patrones inseguros, revisión de contratos.
    
    Args:
        query: Consulta sobre qué buscar (ej: "SQL injection", "reentrancy", "XSS")
    """
    try:
        docs = retriever.invoke(query)
        if not docs:
            return "No se encontraron documentos relevantes para esta consulta."
        
        context = "\n\n---\n\n".join([
            f"📄 Archivo: {d.metadata.get('source', 'N/A')}\n{d.page_content[:500]}..."
            for d in docs
        ])
        return f"CONTEXTO RAG (top-{len(docs)} chunks):\n{context}"
    except Exception as e:
        return f"Error al buscar en RAG: {str(e)}"

@tool
def search_exploits_online(query: str) -> str:
    """Busca exploits, CVEs y técnicas de ataque online usando Tavily.
    Ideal para: investigación de vulnerabilidades conocidas, PoCs públicos, últimas amenazas.
    
    Args:
        query: Qué buscar online (ej: "CVE-2024-1234 exploit", "SQL injection techniques")
    """
    try:
        tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        results = tavily.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_domains=["nvd.nist.gov", "cve.org", "exploit-db.com", "github.com"]
        )
        
        if not results.get("results"):
            return f"No se encontraron resultados online para: {query}"
        
        formatted = "\n\n".join([
            f"🔗 [{r['title']}]({r['url']})\n{r['content'][:300]}..."
            for r in results["results"]
        ])
        return f"RESULTADOS ONLINE:\n{formatted}"
    except Exception as e:
        return f"Error en búsqueda online: {str(e)}"

@tool
def save_finding(vulnerability: str, severity: str, location: str) -> str:
    """Guarda un hallazgo de vulnerabilidad en el estado persistente.
    
    Args:
        vulnerability: Descripción de la vulnerabilidad
        severity: Critical, High, Medium, o Low
        location: Ubicación (archivo:línea o descripción)
    """
    # En producción: guardar en DB/archivo JSON
    timestamp = __import__("datetime").datetime.now().isoformat()
    finding = {
        "timestamp": timestamp,
        "vulnerability": vulnerability,
        "severity": severity,
        "location": location
    }
    print(f"\n🚨 FINDING GUARDADO: {severity} - {vulnerability} en {location}\n")
    return f"✓ Finding guardado exitosamente:\n{finding}"

# Lista de herramientas disponibles
tools = [analyze_code_vulnerabilities, search_exploits_online, save_finding]

# ============================================================================
# MODELOS LLM
# ============================================================================
# Agente principal: Llama 3.1 405B para razonamiento complejo
main_llm = ChatFireworks(
    model="accounts/fireworks/models/llama-v3p1-405b-instruct",
    temperature=0.1,
    max_tokens=4096
).bind_tools(tools)

# Agente rápido: Qwen 32B para consultas simples
fast_llm = ChatFireworks(
    model="accounts/fireworks/models/qwen2p5-32b-instruct",
    temperature=0.0,
    max_tokens=2048
).bind_tools([analyze_code_vulnerabilities])

# ============================================================================
# NODOS DEL GRAFO
# ============================================================================
def router_node(state: AgentState) -> dict:
    """Router inicial: decide qué agente especializado usar."""
    last_msg = state["messages"][-1]
    query = last_msg.content.lower()
    
    # Lógica de routing basada en keywords
    if any(kw in query for kw in ["urgente", "rápido", "quick", "simple"]):
        return {"current_agent": "fast_analyzer"}
    elif any(kw in query for kw in ["exploit", "cve", "online", "busca"]):
        return {"current_agent": "research_agent"}
    else:
        return {"current_agent": "main_agent"}

def main_agent_node(state: AgentState) -> dict:
    """Agente principal: análisis profundo con razonamiento multi-step."""
    system_prompt = """Eres un experto en auditorías de seguridad y bug bounties.

CAPACIDADES DISPONIBLES:
- analyze_code_vulnerabilities: Busca en docs/código cargado
- search_exploits_online: Investiga CVEs/exploits conocidos online
- save_finding: Guarda vulnerabilidades encontradas

METODOLOGÍA DE AUDITORÍA:
1. Analiza el contexto RAG primero con analyze_code_vulnerabilities
2. Busca patrones peligrosos (SQLi, XSS, reentrancy, IDOR, etc.)
3. Si encuentras algo sospechoso, investiga online con search_exploits_online
4. Documenta findings críticos con save_finding (severity: Critical/High/Medium/Low)

IMPORTANTES:
- Responde SIEMPRE en español
- Cita fuentes específicas (archivo:línea)
- Justifica la severidad de cada hallazgo
- Propón mitigaciones concretas"""
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = main_llm.invoke(messages)
    return {"messages": [response]}

def fast_analyzer_node(state: AgentState) -> dict:
    """Analizador rápido para consultas simples."""
    system_prompt = """Eres un analizador rápido de código.
Usa analyze_code_vulnerabilities para consultas simples.
Responde de forma concisa en español."""
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = fast_llm.invoke(messages)
    return {"messages": [response]}

def research_agent_node(state: AgentState) -> dict:
    """Agente especializado en investigación online."""
    system_prompt = """Eres un investigador de seguridad especializado.
Usa SOLO search_exploits_online para encontrar información actualizada.
Resume hallazgos con referencias claras en español."""
    
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = main_llm.invoke(messages)
    return {"messages": [response]}

# Nodo de herramientas (ejecuta tool calls automáticamente)
tools_node = ToolNode(tools)

# ============================================================================
# LÓGICA DE ROUTING CONDICIONAL
# ============================================================================
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Decide si ejecutar tools o terminar."""
    last_message = state["messages"][-1]
    # Si el último mensaje tiene tool_calls, ejecutar herramientas
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

def route_to_agent(state: AgentState) -> str:
    """Enruta al agente apropiado basado en el router."""
    return state.get("current_agent", "main_agent")

# ============================================================================
# CONSTRUCCIÓN DEL GRAFO
# ============================================================================
print("🏗️ Construyendo grafo multi-agente...")

# Crear grafo
workflow = StateGraph(AgentState)

# Agregar nodos
workflow.add_node("router", router_node)
workflow.add_node("main_agent", main_agent_node)
workflow.add_node("fast_analyzer", fast_analyzer_node)
workflow.add_node("research_agent", research_agent_node)
workflow.add_node("tools", tools_node)

# Flujo inicial: START -> router -> agentes específicos
workflow.add_edge(START, "router")
workflow.add_conditional_edges(
    "router",
    route_to_agent,
    {
        "main_agent": "main_agent",
        "fast_analyzer": "fast_analyzer",
        "research_agent": "research_agent"
    }
)

# Cada agente decide si usar tools o terminar
for agent in ["main_agent", "fast_analyzer", "research_agent"]:
    workflow.add_conditional_edges(
        agent,
        should_continue,
        {"tools": "tools", "end": END}
    )

# Después de ejecutar tools, volver al agente que las llamó
workflow.add_conditional_edges(
    "tools",
    lambda state: state.get("current_agent", "main_agent")
)

# Compilar con persistencia de memoria
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

print("✓ Grafo compilado exitosamente\n")

# ============================================================================
# FUNCIÓN DE USO PRINCIPAL
# ============================================================================
def run_audit(question: str, thread_id: str = "audit-001"):
    """
    Ejecuta una consulta de auditoría.
    
    Args:
        question: Pregunta/tarea de auditoría
        thread_id: ID de sesión para persistencia
    """
    config = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": "audit"
        }
    }
    
    print(f"🔍 Iniciando auditoría (thread: {thread_id})...")
    print(f"❓ Pregunta: {question}\n")
    
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config
    )
    
    # Mostrar respuesta
    last_message = result["messages"][-1]
    print("\n" + "="*80)
    print("📋 RESPUESTA DEL AGENTE:")
    print("="*80)
    print(last_message.content)
    print("="*80 + "\n")
    
    return result

# ============================================================================
# EJEMPLOS DE USO
# ============================================================================
if __name__ == "__main__":
    print("\n" + "="*80)
    print("🛡️  SISTEMA MULTI-AGENTE DE AUDITORÍA DE SEGURIDAD")
    print("="*80 + "\n")
    
    # Ejemplo 1: Análisis general con RAG
    print("📌 EJEMPLO 1: Análisis de vulnerabilidades en código cargado\n")
    run_audit(
        question="""Analiza el código cargado buscando:
        1. Vulnerabilidades de SQL Injection
        2. Problemas de validación de inputs
        3. Cualquier otra vulnerabilidad crítica
        
        Documenta los hallazgos con save_finding si encuentras algo.""",
        thread_id="audit-session-001"
    )
    
    # Ejemplo 2: Investigación online (usa research_agent)
    print("\n📌 EJEMPLO 2: Búsqueda de exploits conocidos\n")
    run_audit(
        question="Busca exploits recientes para SQL injection en aplicaciones Python Flask",
        thread_id="audit-session-001"  # Mismo thread = mantiene contexto
    )
    
    # Ejemplo 3: Consulta rápida (usa fast_analyzer)
    print("\n📌 EJEMPLO 3: Consulta rápida sobre mitigaciones\n")
    run_audit(
        question="Urgente: ¿Qué mitigaciones existen para las vulnerabilidades encontradas?",
        thread_id="audit-session-001"
    )
    
    # Visualización del grafo (opcional)
    print("\n📊 Para visualizar el grafo, ejecuta:")
    print("from IPython.display import Image; Image(graph.get_graph().draw_mermaid_png())")
    
    print("\n✅ Demo completada. El sistema está listo para usar.")
    print("\nPara usar el sistema:")
    print("  run_audit('tu pregunta aquí', 'session-id')")
