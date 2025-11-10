import argparse
import json
import pandas as pd
from src.recommender import ContentRecommender, RecommenderConfig

def parse_args():
    p = argparse.ArgumentParser(description="Content-Based Recommender (TF-IDF + Cosine Similarity)")
    p.add_argument("--csv", required=True, help="Path to CSV dataset")
    p.add_argument("--id-col", default="id", help="Unique id column name")
    p.add_argument("--text-col", default="refined_title", help="Text column name")
    p.add_argument("--max-features", type=int, default=50000)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--ngram-min", type=int, default=1)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--use-lemmatization", action="store_true")
    p.add_argument("--topk", type=int, default=10)

    # two modes
    p.add_argument("--query", help="Free text query for recommendations")
    p.add_argument("--item-id", help="Recommend similar items to this id")
    p.add_argument("--evaluate", action="store_true", help="Run evaluation with qrels JSON")
    p.add_argument("--qrels", help="JSON string or path to qrels file")
    return p.parse_args()

def main():
    args = parse_args()
    df = pd.read_csv(args.csv)
    cfg = RecommenderConfig(
        text_col=args.text_col,
        id_col=args.id_col,
        max_features=args.max_features,
        min_df=args.min_df,
        ngram_range=(args.ngram_min, args.ngram_max),
        use_lemmatization=args.use_lemmatization,
    )
    model = ContentRecommender(cfg).fit(df)

    if args.evaluate:
        if not args.qrels:
            raise SystemExit("--evaluate requires --qrels (JSON string or file path)")
        try:
            qrels = json.loads(args.qrels)
        except json.JSONDecodeError:
            with open(args.qrels, "r", encoding="utf-8") as f:
                qrels = json.load(f)
        metrics = model.evaluate(qrels, topk=args.topk)
        print(json.dumps(metrics, indent=2))
        return

    if args.query:
        recs = model.recommend_for_query(args.query, topk=args.topk)
        print(recs.to_string(index=False))
        return

    if args.item_id is not None:
        # try to parse numeric
        try:
            item_id = int(args.item_id)
        except ValueError:
            item_id = args.item_id
        recs = model.recommend_for_id(item_id, topk=args.topk)
        print(recs.to_string(index=False))
        return

    print("Nothing to do. Provide --query or --item-id, or use --evaluate.")

if __name__ == "__main__":
    main()