import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def rating_model(ratings):
    matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating").sort_index(axis=1)
    means = matrix.mean(axis=1)
    centered = matrix.sub(means, axis=0)
    similarity = pd.DataFrame(cosine_similarity(centered.fillna(0).T), index=matrix.columns, columns=matrix.columns)
    global_mean = ratings.rating.mean()

    def predict(user, item):
        if user not in means:
            return global_mean
        if item not in similarity:
            return means[user]
        history = centered.loc[user].dropna()
        neighbours = similarity.loc[item, history.index].drop(item, errors="ignore")
        neighbours = neighbours[neighbours.gt(0)].sort_values(ascending=False, kind="stable").head(10)
        if neighbours.empty:
            return means[user]
        return means[user] + (neighbours * history.loc[neighbours.index]).sum() / neighbours.abs().sum()
    return predict

def top_restaurants(ratings, predict, user, limit=5):
    seen = set(ratings.loc[ratings.user_id.eq(user), "restaurant_id"])
    unseen = set(ratings.restaurant_id) - seen
    scores = [(int(item), float(predict(user, item))) for item in unseen]
    return sorted(scores, key=lambda pair: (-round(pair[1], 6), pair[0]))[:limit]
