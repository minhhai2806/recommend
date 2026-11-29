# Mua Sắm — hệ thống khuyến nghị sản phẩm

Project Flask triển khai các luồng ở chương 3–5 của khóa luận
`21020193_KLTN.pdf`. Giao diện dùng Jinja và dữ liệu vận hành nằm trong SQLite.

## Chạy local

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Mở <http://127.0.0.1:5000/>. Lần chạy đầu tự tạo
`instance/shop.sqlite3` và nạp danh mục từ `models/clean_data.csv`.
Giá VND và số lượng tồn của danh mục mẫu được tạo để thử luồng mua hàng.
Đặt `PORT` nếu cần chạy cổng khác, `SHOP_DATABASE` nếu cần một file SQLite
riêng và `SECRET_KEY` nếu cần giữ phiên đăng nhập qua lần khởi động lại.

- Đăng ký người mua để thử hồ sơ, tìm theo tên, thương hiệu hoặc danh mục,
  yêu thích, đánh giá, chỉnh giỏ hàng, đặt hàng COD và xem lịch sử đơn.
- Đăng ký người bán để thêm sản phẩm và sửa hoặc ẩn sản phẩm của mình.
- Các tài khoản của bản demo mới đăng ký qua biểu mẫu mới. File
  `instance/ecom.sqlite3` thuộc phiên bản lưu thông tin đăng nhập cũ.
- Trang chủ dùng sản phẩm thịnh hành cho tài khoản chưa có lịch sử.
  Khi có lịch sử, hệ thống dùng nội dung TF-IDF và lọc cộng tác theo cosine.
  Điểm lai cân bằng hai tín hiệu khi cả hai khả dụng. Lượt xem, lượt thích,
  đánh giá và đơn đã đặt đều cung cấp tín hiệu.
- `/main` và `/main1` là hai trang thử mô hình với dữ liệu lịch sử Walmart.
  Notebook và `recommendation_evaluation.py` đánh giá mô hình nội dung bằng
  Precision@10, Recall@10, F1@10 và độ trễ.

## Gợi ý đa phương thức tùy chọn

Chuẩn bị ảnh sản phẩm cục bộ theo mã trong URL chi tiết, ví dụ `2.jpg`.
Có thể dùng một phần danh mục. Trình tạo chỉ mục dùng Sentence-BERT
`all-MiniLM-L6-v2` cho văn bản và ResNet50 cho ảnh. Lần đầu chạy sẽ tải trọng số.

```bash
python -m pip install torch torchvision Pillow sentence-transformers
python build_multimodal.py /duong/dan/anh instance/catalog-embeddings.npz
SHOP_MULTIMODAL_INDEX=instance/catalog-embeddings.npz python app.py
```

Có thể dùng chỉ mục trên để gợi ý theo độ tương đồng. Chạy bước tiếp theo
để huấn luyện mạng Fusion học cách kết hợp các tín hiệu.

## Huấn luyện và chạy mạng Fusion

```bash
python -m pip install torch
python train_fusion.py instance/shop-fusion.pt --embeddings instance/catalog-embeddings.npz
SHOP_FUSION_CHECKPOINT=instance/shop-fusion.pt python app.py
```

Bỏ tham số `--embeddings` để huấn luyện bản dùng văn bản, danh mục,
thương hiệu, đồ thị tương tác và lịch sử người dùng mà không cần ảnh.
Lệnh train đọc dữ liệu đánh giá Walmart và hành vi trong SQLite, giữ lại một
tương tác của mỗi tài khoản có từ hai tín hiệu tích cực để đánh giá, rồi in
Precision@10, Recall@10, F1@10 và độ trễ. Đồ thị đồng tương tác được xây dựng
từ phần dữ liệu train. Mô hình PyTorch dùng BCEWithLogitsLoss và Adam.

Khi bật checkpoint, điểm mạng Fusion chiếm 40% và điểm gợi ý hiện tại chiếm
60% với sản phẩm khớp chỉ mục. Khách mới ở trang chủ vẫn nhận sản phẩm thịnh
hành. Sản phẩm mới hoặc đã sửa nội dung dùng điểm gợi ý hiện tại cho đến
lần huấn luyện tiếp theo. Để cập nhật vector ảnh và văn bản, chạy lại
`build_multimodal.py` trước khi train. Ảnh Walmart dùng cho lần chạy thử nằm
trong `instance/product-images/`. Checkpoint chứa ánh xạ mã tài khoản
cục bộ và được lưu trong thư mục `instance`, bên ngoài Git.

## So sánh ba cấu hình gợi ý

```bash
.venv-fusion/bin/python recommendationcode.py
```

Script huấn luyện hai bản Fusion trên cùng dữ liệu rồi in bảng kết quả
Hybrid, Hybrid + Fusion không ảnh và Hybrid + Fusion có ảnh. Mở hai ô cuối
trong `recommendations code.ipynb` để xem phương pháp, kết quả và chạy lại.

## Giới thiệu repo gốc

Building an E-Commerce Recommendation System with Flask and Machine Learning

Introduction: 
In today's digital era, e-commerce platforms are becoming increasingly popular, offering a vast array of products to consumers worldwide. However, with the abundance of choices, it can be overwhelming for users to find products that match their preferences. To address this challenge, implementing a recommendation system can significantly enhance the user experience by providing personalized product suggestions. In this article, we'll explore the process of building an e-commerce recommendation system using Flask and machine learning techniques, including content-based, collaborative filtering, hybrid, and multi-model recommendations.
Understanding Recommendation Systems:

Recommendation systems are algorithms designed to predict user preferences and suggest items that they are likely to enjoy.
There are several types of recommendation systems, including content-based, collaborative filtering, and hybrid approaches.
Content-based recommendation systems analyze item attributes and user preferences to recommend similar items.
Collaborative filtering recommendation systems rely on user behavior data, such as ratings and interactions, to make predictions.
Hybrid recommendation systems combine multiple approaches to provide more accurate and diverse recommendations.
Multi-model recommendation systems leverage different machine learning models to cater to various user preferences and item characteristics.

Building the Recommendation System:

We'll start by collecting and preprocessing the e-commerce dataset, including product attributes, user ratings, and interactions.
Next, we'll implement content-based recommendation algorithms to suggest products based on their features and user preferences.
We'll then develop collaborative filtering models using techniques like matrix factorization and neighborhood-based methods to predict user-item interactions.
To enhance recommendation accuracy and coverage, we'll create hybrid models that combine content-based and collaborative filtering approaches.
Additionally, we'll explore multi-model recommendation strategies, integrating multiple machine learning models to provide diverse recommendations.
Throughout the development process, we'll utilize Python libraries such as NumPy, pandas, scikit-learn, and TensorFlow for data manipulation, model training, and evaluation.

Integrating with Flask and E-Commerce Website:

After building the recommendation system, we'll integrate it with a Flask web application to provide a user-friendly interface.
The Flask application will include features such as user registration, product browsing, search functionality, and recommendation display.
We'll leverage Flask's routing capabilities to handle user requests and render dynamic web pages with personalized recommendations.
Furthermore, we'll implement user authentication and session management to ensure a secure and seamless browsing experience.
The e-commerce website will feature product cards displaying essential information, including images, descriptions, prices, and ratings.
Users will have the option to interact with the recommendation system by providing feedback, such as ratings and likes, to improve future recommendations.

Conclusion: 
Building an e-commerce recommendation system with Flask and machine learning techniques offers numerous benefits, including enhanced user engagement, increased sales, and improved customer satisfaction. By leveraging content-based, collaborative filtering, hybrid, and multi-model recommendation approaches, businesses can deliver personalized product suggestions tailored to individual user preferences. Integrating the recommendation system with a Flask-based e-commerce website provides a seamless shopping experience, empowering users to discover relevant products efficiently. As e-commerce continues to evolve, implementing advanced recommendation systems remains a valuable strategy for driving growth and fostering customer loyalty in the digital marketplace.
By following this comprehensive guide, developers can embark on their journey to create sophisticated recommendation systems and elevate the e-commerce experience for users worldwide.
