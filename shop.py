"""Storefront, account management, and checkout for the Flask application."""

import os
import secrets
import sqlite3
from datetime import date
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit

from flask import (
    Blueprint, abort, current_app, flash, g, redirect, render_template,
    request, session, url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from shop_recommendations import recommend

shop = Blueprint("shop", __name__, template_folder="templates")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE UNIQUE,
    email TEXT NOT NULL COLLATE NOCASE UNIQUE, phone TEXT UNIQUE,
    password_hash TEXT NOT NULL, address TEXT NOT NULL DEFAULT '',
    birth_date TEXT, role TEXT NOT NULL CHECK(role IN ('customer', 'seller'))
);
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY, seller_id INTEGER REFERENCES users(id),
    name TEXT NOT NULL, description TEXT NOT NULL, category TEXT NOT NULL,
    brand TEXT NOT NULL, image TEXT NOT NULL, price INTEGER NOT NULL CHECK(price > 0),
    stock INTEGER NOT NULL CHECK(stock >= 0), active INTEGER NOT NULL DEFAULT 1,
    catalog_rating REAL NOT NULL DEFAULT 0, catalog_reviews INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS product_seller ON products(seller_id);
CREATE TABLE IF NOT EXISTS interactions (
    user_id INTEGER NOT NULL REFERENCES users(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    kind TEXT NOT NULL CHECK(kind IN ('view', 'purchase', 'like')),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, product_id, kind)
);
CREATE TABLE IF NOT EXISTS reviews (
    user_id INTEGER NOT NULL REFERENCES users(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), comment TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, product_id)
);
CREATE INDEX IF NOT EXISTS reviews_product ON reviews(product_id);
CREATE TABLE IF NOT EXISTS cart_items (
    user_id INTEGER NOT NULL REFERENCES users(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL CHECK(quantity > 0), PRIMARY KEY(user_id, product_id)
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    recipient TEXT NOT NULL, phone TEXT NOT NULL, address TEXT NOT NULL,
    total INTEGER NOT NULL CHECK(total > 0), created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS orders_user ON orders(user_id);
CREATE TABLE IF NOT EXISTS order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    name TEXT NOT NULL, price INTEGER NOT NULL, quantity INTEGER NOT NULL,
    PRIMARY KEY(order_id, product_id)
);
CREATE TABLE IF NOT EXISTS catalog_import (version INTEGER PRIMARY KEY);
"""


def connect():
    connection = sqlite3.connect(current_app.config["SHOP_DATABASE"], timeout=10)
    connection.row_factory = sqlite3.Row
    connection.create_function("casefold", 1, str.casefold, deterministic=True)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def database():
    if "shop_db" not in g:
        g.shop_db = connect()
    return g.shop_db


def image_url(value):
    try:
        parsed = urlsplit(value)
        return value if parsed.scheme in ("http", "https") and parsed.hostname else ""
    except ValueError:
        return ""


def init_shop(app, catalog):
    app.config["SHOP_DATABASE"] = os.getenv(
        "SHOP_DATABASE", str(Path(app.instance_path) / "shop.sqlite3")
    )
    Path(app.config["SHOP_DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    app.register_blueprint(shop)

    @app.teardown_appcontext
    def close_shop_db(error):
        connection = g.pop("shop_db", None)
        if connection is not None:
            connection.close()

    @app.template_filter("vnd")
    def vnd(value):
        return f"{value:,}".replace(",", ".") + " ₫"

    with app.app_context():
        connection = database()
        connection.executescript(SCHEMA)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM catalog_import WHERE version = 1").fetchone():
                return
            products = catalog.dropna(subset=["Name", "ProdID"]).drop_duplicates("ProdID")
            rows = []
            for row in products.fillna("").itertuples():
                key = int(row.ProdID)
                rows.append((
                    key, row.Name, row.Description, row.Category.split(",")[0].strip().title() or "Khác",
                    row.Brand.title(), image_url(row.ImageURL.split("|")[0].strip()),
                    (9 + key % 120) * 10000, 20 + key % 81,
                    float(row.Rating or 0), int(row.ReviewCount or 0),
                ))
            connection.executemany(
                """INSERT INTO products
                   (id, name, description, category, brand, image, price, stock, catalog_rating, catalog_reviews)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows,
            )
            connection.execute("INSERT INTO catalog_import VALUES (1)")


@shop.before_request
def load_account():
    if request.method == "POST":
        expected = session.get("csrf", "")
        provided = request.form.get("csrf", "")
        if not expected or not secrets.compare_digest(expected.encode("ascii"), provided.encode("utf-8")):
            abort(400, "Biểu mẫu đã hết hạn. Vui lòng tải lại trang.")
    session.setdefault("csrf", secrets.token_urlsafe(32))
    g.account = None
    g.cart_count = 0
    if "account_id" in session:
        db = database()
        g.account = db.execute("SELECT * FROM users WHERE id = ?", (session["account_id"],)).fetchone()
        if g.account:
            g.cart_count = db.execute(
                "SELECT COALESCE(SUM(quantity), 0) FROM cart_items WHERE user_id = ?",
                (g.account["id"],),
            ).fetchone()[0]


def account_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.account is None:
            flash("Đăng nhập để tiếp tục.", "error")
            return redirect(url_for("shop.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def form(name, limit=200):
    return request.form.get(name, "").strip()[:limit]


def number(name):
    try:
        return int(request.form.get(name, ""))
    except ValueError:
        return None


def safe_next():
    path = request.args.get("next", "")
    if path.startswith("/") and not path.startswith("//") and "\\" not in path and path.isprintable():
        return path
    return url_for("shop.home")


@shop.route("/signup", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name, email, phone = form("name", 80), form("email", 254).lower(), form("phone", 30)
        password = request.form.get("password", "")
        if not name or "@" not in email or not 8 <= len(password) <= 256:
            flash("Nhập tên, email hợp lệ và mật khẩu từ 8 đến 256 ký tự.", "error")
        else:
            db = database()
            try:
                with db:
                    user_id = db.execute(
                        "INSERT INTO users(name,email,phone,password_hash,role) VALUES (?,?,?,?,?)",
                        (name, email, phone or None, generate_password_hash(password),
                         "seller" if form("role") == "seller" else "customer"),
                    ).lastrowid
            except sqlite3.IntegrityError:
                flash("Tên, email hoặc số điện thoại đã được sử dụng.", "error")
            else:
                session.clear()
                session["account_id"] = user_id
                return redirect(safe_next())
    return render_template("shop/account.html", page="register")


@shop.route("/signin", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        identity = form("identity", 254)
        password = request.form.get("password", "")
        user = database().execute(
            "SELECT * FROM users WHERE email = ? OR phone = ?", (identity, identity),
        ).fetchone()
        if user and len(password) <= 256 and check_password_hash(user["password_hash"], password):
            session.clear()
            session["account_id"] = user["id"]
            return redirect(safe_next())
        flash("Thông tin đăng nhập không chính xác.", "error")
    return render_template("shop/account.html", page="login")


@shop.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("shop.home"))


@shop.route("/profile", methods=["GET", "POST"])
@account_required
def profile():
    if request.method == "POST":
        name, email, phone = form("name", 80), form("email", 254).lower(), form("phone", 30)
        birth_date, password = form("birth_date", 10), request.form.get("new_password", "")
        try:
            if birth_date and date.fromisoformat(birth_date) > date.today():
                raise ValueError("Ngày sinh không hợp lệ.")
            if not name or "@" not in email:
                raise ValueError("Nhập tên và email hợp lệ.")
            password_hash = g.account["password_hash"]
            if password:
                current = request.form.get("current_password", "")
                if len(current) > 256 or not check_password_hash(password_hash, current):
                    raise ValueError("Mật khẩu hiện tại không chính xác.")
                if not 8 <= len(password) <= 256:
                    raise ValueError("Mật khẩu mới phải có từ 8 đến 256 ký tự.")
                password_hash = generate_password_hash(password)
            db = database()
            with db:
                db.execute(
                    "UPDATE users SET name=?, email=?, phone=?, address=?, birth_date=?, password_hash=? WHERE id=?",
                    (name, email, phone or None, form("address", 400), birth_date or None, password_hash, g.account["id"]),
                )
        except ValueError as error:
            flash(str(error), "error")
        except sqlite3.IntegrityError:
            flash("Tên, email hoặc số điện thoại đã được sử dụng.", "error")
        else:
            flash("Đã cập nhật tài khoản.", "success")
            return redirect(url_for("shop.profile"))
    return render_template("shop/account.html", page="profile")


@shop.get("/index")
@shop.get("/")
def home():
    db = database()
    query = request.args.get("q", "").strip()[:150]
    category = request.args.get("category", "")[:100]
    page = max(request.args.get("page", 1, type=int), 1)
    page = min(page, 100000)
    where = "active = 1"
    params = []
    if query:
        where += " AND (instr(casefold(name), ?) OR instr(casefold(brand), ?))"
        params.extend((query.casefold(), query.casefold()))
    if category:
        where += " AND category = ?"
        params.append(category)
    rows = db.execute(
        f"""SELECT * FROM products WHERE {where}
             ORDER BY catalog_reviews DESC, catalog_rating DESC, id
             LIMIT 25 OFFSET ?""", (*params, (page - 1) * 24),
    ).fetchall()
    categories = db.execute(
        "SELECT DISTINCT category FROM products WHERE active = 1 ORDER BY category"
    ).fetchall()
    featured, source = [], ""
    if not query and not category and page == 1:
        featured, source = recommend(db, user_id=g.account["id"] if g.account else None, limit=4)
    return render_template("shop/home.html", products=rows[:24], more=len(rows) > 24,
                           q=query, category=category, categories=categories, page=page,
                           featured=featured, source=source)


def product_or_404(product_id):
    product = database().execute(
        "SELECT * FROM products WHERE id = ? AND active = 1", (product_id,),
    ).fetchone()
    if product is None:
        abort(404)
    return product


def record_interaction(db, uid, pid, kind):
    db.execute(
        """INSERT INTO interactions(user_id,product_id,kind) VALUES (?,?,?)
           ON CONFLICT(user_id,product_id,kind) DO UPDATE SET updated_at = CURRENT_TIMESTAMP""",
        (uid, pid, kind),
    )


@shop.get("/products/<int(signed=True):product_id>")
def detail(product_id):
    product = product_or_404(product_id)
    db = database()
    uid = g.account["id"] if g.account else None
    liked = False
    if uid:
        with db:
            record_interaction(db, uid, product_id, "view")
        liked = db.execute(
            "SELECT 1 FROM interactions WHERE user_id=? AND product_id=? AND kind='like'",
            (uid, product_id),
        ).fetchone()
    reviews = db.execute(
        """SELECT reviews.*, users.name FROM reviews JOIN users ON users.id = reviews.user_id
           WHERE product_id = ? ORDER BY updated_at DESC""", (product_id,),
    ).fetchall()
    own_review = next((review for review in reviews if review["user_id"] == uid), None)
    suggestions, source = recommend(db, user_id=uid, product_id=product_id, limit=4)
    return render_template("shop/detail.html", product=product, liked=liked, reviews=reviews,
                           own_review=own_review, featured=suggestions, source=source)


@shop.post("/products/<int(signed=True):product_id>/review")
@account_required
def review(product_id):
    product_or_404(product_id)
    rating, comment = number("rating"), form("comment", 2000)
    if rating not in range(1, 6) or not comment:
        flash("Chọn từ 1 đến 5 sao và nhập nhận xét.", "error")
    else:
        db = database()
        with db:
            db.execute(
                """INSERT INTO reviews(user_id,product_id,rating,comment) VALUES (?,?,?,?)
                   ON CONFLICT(user_id,product_id) DO UPDATE SET rating=excluded.rating,
                   comment=excluded.comment, updated_at=CURRENT_TIMESTAMP""",
                (g.account["id"], product_id, rating, comment),
            )
        flash("Đã lưu đánh giá.", "success")
    return redirect(url_for("shop.detail", product_id=product_id, _anchor="reviews"))


@shop.post("/products/<int(signed=True):product_id>/like")
@account_required
def like(product_id):
    product_or_404(product_id)
    db, uid = database(), g.account["id"]
    with db:
        removed = db.execute(
            "DELETE FROM interactions WHERE user_id=? AND product_id=? AND kind='like'",
            (uid, product_id),
        ).rowcount
        if not removed:
            record_interaction(db, uid, product_id, "like")
    return redirect(url_for("shop.detail", product_id=product_id))


def cart_rows(db, uid):
    return db.execute(
        """SELECT products.*, cart_items.quantity FROM cart_items
           JOIN products ON products.id = cart_items.product_id
           WHERE cart_items.user_id = ? ORDER BY products.name""", (uid,),
    ).fetchall()


@shop.get("/cart")
@account_required
def cart():
    items = cart_rows(database(), g.account["id"])
    return render_template("shop/cart.html", items=items,
                           total=sum(item["price"] * item["quantity"] for item in items))


@shop.post("/cart/<int(signed=True):product_id>")
@account_required
def update_cart(product_id):
    db, uid = database(), g.account["id"]
    action = form("action")
    amount = number("quantity")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if action == "remove":
            db.execute("DELETE FROM cart_items WHERE user_id=? AND product_id=?", (uid, product_id))
        else:
            product = product_or_404(product_id)
            previous = db.execute(
                "SELECT quantity FROM cart_items WHERE user_id=? AND product_id=?", (uid, product_id)
            ).fetchone()
            if action == "add" and amount is not None and amount > 0 and previous:
                amount += previous["quantity"]
            if amount is None or not 1 <= amount <= product["stock"]:
                flash("Số lượng vượt quá tồn kho hoặc không hợp lệ.", "error")
            else:
                db.execute(
                    """INSERT INTO cart_items VALUES (?,?,?) ON CONFLICT(user_id,product_id)
                       DO UPDATE SET quantity = excluded.quantity""", (uid, product_id, amount),
                )
                flash("Đã cập nhật giỏ hàng.", "success")
    return redirect(url_for("shop.cart"))


@shop.post("/checkout")
@account_required
def checkout():
    db, uid = database(), g.account["id"]
    recipient, phone, address = form("recipient", 80), form("phone", 30), form("address", 400)
    if not all((recipient, phone, address)):
        flash("Điền đầy đủ thông tin giao hàng.", "error")
        return redirect(url_for("shop.cart"))
    with db:
        db.execute("BEGIN IMMEDIATE")
        items = cart_rows(db, uid)
        if not items or any(not item["active"] or item["quantity"] > item["stock"] for item in items):
            flash("Giỏ trống hoặc có sản phẩm hết hàng. Kiểm tra lại số lượng.", "error")
            return redirect(url_for("shop.cart"))
        order_id = db.execute(
            "INSERT INTO orders(user_id,recipient,phone,address,total) VALUES (?,?,?,?,?)",
            (uid, recipient, phone, address, sum(item["quantity"] * item["price"] for item in items)),
        ).lastrowid
        for item in items:
            db.execute(
                "INSERT INTO order_items VALUES (?,?,?,?,?)",
                (order_id, item["id"], item["name"], item["price"], item["quantity"]),
            )
            db.execute("UPDATE products SET stock=stock-? WHERE id=?", (item["quantity"], item["id"]))
            record_interaction(db, uid, item["id"], "purchase")
        db.execute("DELETE FROM cart_items WHERE user_id=?", (uid,))
    flash(f"Đã đặt đơn #{order_id}. Thanh toán khi nhận hàng.", "success")
    return redirect(url_for("shop.orders"))


@shop.get("/orders")
@account_required
def orders():
    records = database().execute(
        """SELECT orders.*, order_items.name, order_items.price, order_items.quantity
           FROM orders JOIN order_items ON order_items.order_id = orders.id
           WHERE orders.user_id=? ORDER BY orders.id DESC, order_items.name""", (g.account["id"],),
    ).fetchall()
    return render_template("shop/orders.html", orders=records)


def seller_required(view):
    @wraps(view)
    @account_required
    def wrapped(*args, **kwargs):
        if g.account["role"] != "seller":
            abort(403)
        return view(*args, **kwargs)
    return wrapped


@shop.get("/seller")
@seller_required
def seller():
    items = database().execute(
        "SELECT * FROM products WHERE seller_id=? AND active=1 ORDER BY id DESC", (g.account["id"],),
    ).fetchall()
    return render_template("shop/seller.html", items=items)


@shop.route("/seller/products/new", methods=["GET", "POST"])
@shop.route("/seller/products/<int(signed=True):product_id>", methods=["GET", "POST"])
@seller_required
def edit_product(product_id=None):
    db, uid = database(), g.account["id"]
    product = None
    if product_id is not None:
        product = product_or_404(product_id)
        if product["seller_id"] != uid:
            abort(403)
    if request.method == "POST":
        if product and form("action") == "delete":
            with db:
                db.execute("UPDATE products SET active=0 WHERE id=? AND seller_id=?", (product_id, uid))
            flash("Đã ẩn sản phẩm khỏi cửa hàng.", "success")
            return redirect(url_for("shop.seller"))
        name, category, description = form("name"), form("category", 80), form("description", 5000)
        brand, image = form("brand", 80), form("image", 1500)
        price, stock = number("price"), number("stock")
        if (not name or not category or not price or not 0 < price <= 1_000_000_000
                or stock is None or not 0 <= stock <= 1_000_000 or (image and not image_url(image))):
            flash("Kiểm tra tên, danh mục, giá, tồn kho và URL ảnh.", "error")
        else:
            values = (name, description, category, brand, image, price, stock)
            with db:
                if product:
                    db.execute(
                        """UPDATE products SET name=?,description=?,category=?,brand=?,image=?,price=?,stock=?
                           WHERE id=? AND seller_id=? AND active=1""", (*values, product_id, uid),
                    )
                else:
                    db.execute(
                        """INSERT INTO products(name,description,category,brand,image,price,stock,seller_id)
                           VALUES (?,?,?,?,?,?,?,?)""", (*values, uid),
                    )
            flash("Đã lưu sản phẩm.", "success")
            return redirect(url_for("shop.seller"))
    return render_template("shop/edit.html", product=product)
