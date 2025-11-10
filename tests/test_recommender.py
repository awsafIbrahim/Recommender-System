import pandas as pd
from src.recommender import ContentRecommender, RecommenderConfig

def test_fit_and_recommend():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "refined_title": [
            "Neural networks for image recognition",
            "Convolutional neural networks for vision",
            "Classical music theory and harmony"
        ]
    })
    model = ContentRecommender(RecommenderConfig()).fit(df)
    out = model.recommend_for_query("neural networks for images", topk=2)
    assert len(out) == 2
    assert set(out.columns) == {"id", "refined_title", "score"}