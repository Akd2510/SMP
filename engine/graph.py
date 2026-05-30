from langgraph.graph import END, START, StateGraph

from .nodes.ingestion import data_ingestion_node
from .nodes.ml_weight import ml_weight_optimizer_node
from .nodes.router import sector_router_node
from .nodes.sentiment import nlp_sentiment_node
from .nodes.valuation import advanced_range_valuation_node
from .state import QuantEngineState


def compile_quant_engine():
    workflow = StateGraph(QuantEngineState)

    # Map Nodes
    workflow.add_node("data_ingestion", data_ingestion_node)
    workflow.add_node("sector_router", sector_router_node)
    workflow.add_node("nlp_sentiment", nlp_sentiment_node)
    workflow.add_node("ml_weight_optimizer", ml_weight_optimizer_node)
    workflow.add_node("advanced_range_valuation", advanced_range_valuation_node)

    # Establish Sequences
    workflow.add_edge(START, "data_ingestion")
    workflow.add_edge("data_ingestion", "sector_router")
    workflow.add_edge("sector_router", "nlp_sentiment")
    workflow.add_edge("nlp_sentiment", "ml_weight_optimizer")
    workflow.add_edge("ml_weight_optimizer", "advanced_range_valuation")
    workflow.add_edge("advanced_range_valuation", END)

    return workflow.compile()
