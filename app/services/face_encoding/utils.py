import os
from loguru import logger
from insightface.app.common import Face


def ensure_models_downloaded(model_name: str = "buffalo_l") -> bool:
    """
    Checks if the InsightFace model pack is available in the expected directory.
    InsightFace automatically downloads models to ~/.insightface/models/
    
    Args:
        model_name: The name of the model pack to check.
        
    Returns:
        True if the model folder exists, False otherwise.
    """
    # InsightFace typically saves models in the user's home directory
    home_dir = os.path.expanduser("~")
    model_dir = os.path.join(home_dir, ".insightface", "models", model_name)
    
    if os.path.exists(model_dir) and os.path.isdir(model_dir):
        logger.info(f"Model pack '{model_name}' found at {model_dir}.")
        return True
    
    logger.warning(
        f"Model pack '{model_name}' not found locally at {model_dir}. "
        "It will be downloaded automatically upon first initialization of FaceEncoder if internet access is available."
    )
    return False


def calculate_similarity(emb1: list, emb2: list) -> float:
    """
    Calculate cosine similarity between two face embeddings.
    
    Args:
        emb1: First embedding vector.
        emb2: Second embedding vector.
        
    Returns:
        Cosine similarity score [-1.0, 1.0]. Higher is more similar.
    """
    import numpy as np
    vec1 = np.array(emb1)
    vec2 = np.array(emb2)
    
    # Assuming embeddings are already normalized (L2 norm = 1)
    similarity = np.dot(vec1, vec2)
    return float(similarity)
