from flask import Flask, request, render_template, jsonify
import pandas as pd
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import os
from pathlib import Path
from secrets import token_urlsafe

from shop import init_shop

app = Flask(__name__)

# load files===========================================================================================================
train_data = pd.read_csv(Path(__file__).resolve().parent / "models" / "clean_data.csv")
recommendation_catalog = train_data
content_tfidf_matrix = TfidfVectorizer(stop_words="english").fit_transform(
    recommendation_catalog["Tags"].fillna("").astype(str)
)

app.secret_key = os.environ.get("SECRET_KEY") or token_urlsafe(32)
app.config.update(SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=128 * 1024)
init_shop(app, recommendation_catalog)

# Recommendations functions============================================================================================
# Function to truncate product name
def truncate(text, length):
    if len(text) > length:
        return text[:length] + "..."
    else:
        return text


def content_based_recommendations(train_data, item_name, top_n=10):
    data = train_data.reset_index(drop=True)
    if item_name not in data["Name"].values:
        print(f"Item '{item_name}' not found in the training data.")
        return pd.DataFrame()

    if train_data is recommendation_catalog:
        tfidf_matrix_content = content_tfidf_matrix
    else:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix_content = vectorizer.fit_transform(
            data["Tags"].fillna("").astype(str)
        )

    # Find the index of the item
    item_index = int(data.index[data["Name"] == item_name][0])

    # Calculate similarities for this item only to keep each request lightweight.
    similarities = cosine_similarity(
        tfidf_matrix_content[item_index], tfidf_matrix_content
    ).ravel()
    similar_items = list(enumerate(similarities))

    # Sort similar items by similarity score in descending order
    similar_items = sorted(similar_items, key=lambda x: x[1], reverse=True)

    # Get the top N most similar items (excluding the item itself)
    top_similar_items = [
        item for item in similar_items if item[0] != item_index
    ][:top_n]

    # Get the indices of the top similar items
    recommended_item_indices = [x[0] for x in top_similar_items]

    # Get the details of the top similar items
    recommended_items_details = data.iloc[recommended_item_indices][['Name', 'ReviewCount', 'Brand', 'ImageURL', 'Rating']]

    return recommended_items_details

def collaborative_filtering_recommendations(train_data, target_user_id, top_n=10):
    # Create the user-item matrix
    user_item_matrix = train_data.pivot_table(index='ID', columns='ProdID', values='Rating', aggfunc='mean').fillna(0)

    # Calculate the user similarity matrix using cosine similarity
    user_similarity = cosine_similarity(user_item_matrix)

    # Find the index of the target user in the matrix
    target_user_index = user_item_matrix.index.get_loc(target_user_id)

    # Get the similarity scores for the target user
    user_similarities = user_similarity[target_user_index]

    # Sort the users by similarity in descending order (excluding the target user)
    similar_users_indices = user_similarities.argsort()[::-1][1:]

    # Generate recommendations based on similar users
    recommended_items = []

    for user_index in similar_users_indices:
        rated_by_similar_user = user_item_matrix.iloc[user_index]
        not_rated_by_target_user = (rated_by_similar_user > 0) & (user_item_matrix.iloc[target_user_index] == 0)

        recommended_items.extend(user_item_matrix.columns[not_rated_by_target_user])

        if len(recommended_items) >= top_n:
            break

    # Giữ lại đúng top_n phần tử duy nhất
    recommended_items = list(dict.fromkeys(recommended_items))[:top_n]  # loại trùng và lấy n đầu tiên

    # Get the details of recommended items
    recommended_items_details = train_data[train_data['ProdID'].isin(recommended_items)][['Name', 'ReviewCount', 'Brand', 'ImageURL', 'Rating']]

    # Loại bỏ trùng tên nếu cần và giới hạn lại top_n kết quả
    recommended_items_details = recommended_items_details.drop_duplicates(subset='Name').head(top_n)

    return recommended_items_details




@app.route("/autocomplete", methods=["GET"])
def autocomplete():
    search = request.args.get("q", "").lower().strip()
    if not search:
        return jsonify([])

    # Gợi ý sản phẩm BẮT ĐẦU bằng chuỗi tìm kiếm
    suggestions = train_data[train_data['Name'].str.lower().str.startswith(search)]
    return jsonify(suggestions['Name'].head(10).tolist())



@app.route("/main")
def main():
    return render_template(
        "recommendations.html",
        mode="content",
        recommendations=None,
        catalog_count=len(recommendation_catalog),
    )

@app.route("/main1")
def main1():
    return render_template(
        "recommendations.html",
        mode="collaborative",
        recommendations=None,
        catalog_count=len(recommendation_catalog),
    )

@app.route("/recommendations", methods=['POST', 'GET'])
def recommendations():
    if request.method == 'POST':
        prod = request.form.get("prod", "").strip()
        try:
            nbr = int(request.form.get("nbr", "10"))
        except (TypeError, ValueError):
            nbr = 0

        if not prod or not 1 <= nbr <= 24:
            return render_template(
                "recommendations.html",
                mode="content",
                recommendations=None,
                error="Nhập tên sản phẩm và chọn số lượng từ 1 đến 24.",
                query=prod,
                top_n=10,
                catalog_count=len(recommendation_catalog),
            )

        started_at = time.perf_counter()
        content_based_rec = content_based_recommendations(
            recommendation_catalog, prod, top_n=nbr
        )
        response_time_ms = (time.perf_counter() - started_at) * 1000

        if content_based_rec.empty:
            return render_template(
                "recommendations.html",
                mode="content",
                recommendations=None,
                error="Không tìm thấy sản phẩm phù hợp trong danh mục.",
                query=prod,
                top_n=nbr,
                response_time_ms=response_time_ms,
                catalog_count=len(recommendation_catalog),
            )
        return render_template(
            "recommendations.html",
            mode="content",
            recommendations=content_based_rec,
            query=prod,
            top_n=nbr,
            response_time_ms=response_time_ms,
            catalog_count=len(recommendation_catalog),
        )
    return main()



@app.route("/recommendations1", methods=['POST', 'GET'])
def recommendations1():
    if request.method == 'POST':
        try:
            target_user_id = int(request.form.get("target_user_id", ""))
            nbr = int(request.form.get("nbr", "10"))
        except (ValueError, TypeError):
            return render_template(
                "recommendations.html",
                mode="collaborative",
                recommendations=None,
                error="Nhập mã người dùng hợp lệ và chọn số lượng từ 1 đến 24.",
                top_n=10,
                catalog_count=len(recommendation_catalog),
            )

        if not 1 <= nbr <= 24:
            return render_template(
                "recommendations.html",
                mode="collaborative",
                recommendations=None,
                error="Số lượng gợi ý phải nằm trong khoảng 1 đến 24.",
                query=target_user_id,
                top_n=10,
                catalog_count=len(recommendation_catalog),
            )

        started_at = time.perf_counter()
        try:
            content_based_rec1 = collaborative_filtering_recommendations(
                recommendation_catalog, target_user_id, top_n=nbr
            )
        except KeyError:
            return render_template(
                "recommendations.html",
                mode="collaborative",
                recommendations=None,
                error=f"Không tìm thấy người dùng {target_user_id} trong dữ liệu.",
                query=target_user_id,
                top_n=nbr,
                catalog_count=len(recommendation_catalog),
            )
        response_time_ms = (time.perf_counter() - started_at) * 1000

        if content_based_rec1.empty:
            return render_template(
                "recommendations.html",
                mode="collaborative",
                recommendations=None,
                error="Chưa có gợi ý phù hợp cho người dùng này.",
                query=target_user_id,
                top_n=nbr,
                response_time_ms=response_time_ms,
                catalog_count=len(recommendation_catalog),
            )
        return render_template(
            "recommendations.html",
            mode="collaborative",
            recommendations=content_based_rec1,
            query=target_user_id,
            top_n=nbr,
            response_time_ms=response_time_ms,
            catalog_count=len(recommendation_catalog),
        )
    return main1()


if __name__=='__main__':
    app.run(port=int(os.environ.get("PORT", "5000")))