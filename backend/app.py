import os
import io
import hmac
import json
import base64
import hashlib
import secrets
import sqlite3
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware

from database import migrate as migrate_database


# ==========================================
# KONFIGURASI & INISIALISASI AWAL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "tani_sehat.db"

AVAILABLE_PLANTS = ["tomat", "jagung", "cabai"]
TOKEN_SECRET = os.getenv("TANI_SEHAT_TOKEN_SECRET", "GANTI_SECRET_INI_SEBELUM_DEPLOY").encode()
SHIPPING_COST = 12000

# Jalankan migrasi idempotent saat aplikasi mulai. Data lama/riwayat dipertahankan.
migrate_database()

app = FastAPI(
    title="Tani Sehat API",
    description="API prediksi penyakit tanaman menggunakan MobileNetV2",
    version="1.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# KONEKSI DATABASE SQLITE & AUTENTIKASI
# ==========================================

def get_db_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database tidak ditemukan: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_token(user_id: int) -> str:
    payload = f"{user_id}:{int(datetime.now(timezone.utc).timestamp())}"
    encoded = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    signature = hmac.new(TOKEN_SECRET, encoded.encode(), hashlib.sha256).hexdigest()
    return f"{encoded}.{signature}"


def authenticated_user(authorization: Optional[str]) -> int:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Silakan login terlebih dahulu.")
    token = authorization[7:].strip()
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(TOKEN_SECRET, encoded.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("signature")
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode()
        user_id_s, issued_s = payload.split(":", 1)
        user_id, issued = int(user_id_s), int(issued_s)
        now = int(datetime.now(timezone.utc).timestamp())
        if issued > now or now - issued > 60 * 60 * 24 * 30:
            raise ValueError("expired")
        return user_id
    except Exception:
        raise HTTPException(status_code=401, detail="Token tidak valid atau kedaluwarsa.")


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 210000)
    return f"pbkdf2_sha256$210000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_b64, digest_b64 = stored.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def get_disease_info(plant, class_name):
    conn = get_db_connection()
    try:
        result = conn.execute("""SELECT penyakit.id, penyakit.nama_penyakit,
            penyakit.kondisi, penyakit.gejala, penyakit.penyebab, penyakit.deskripsi
            FROM penyakit JOIN tanaman ON penyakit.tanaman_id=tanaman.id
            WHERE tanaman.kode=? AND penyakit.class_name=?""", (plant, class_name)).fetchone()
        if not result:
            return None
        data = dict(result)
        data["handling"] = [r[0] for r in conn.execute(
            "SELECT langkah FROM penanganan WHERE penyakit_id=? ORDER BY urutan,id", (data["id"],))]
        data["recommended_products"] = [dict(r) for r in conn.execute("""SELECT pr.kode,pr.nama,
            pr.kategori,pr.harga,pr.harga_promo,pr.stok,pp.catatan
            FROM penyakit_produk pp JOIN produk pr ON pr.kode=pp.produk_kode
            WHERE pp.penyakit_id=? AND pr.aktif=1""", (data["id"],))]
        return data
    finally:
        conn.close()


def save_prediction(plant, disease_id, image_name, confidence, user_id=None):
    conn = get_db_connection()
    try:
        conn.execute("""
            INSERT INTO riwayat_prediksi (
                tanaman_id, penyakit_id, nama_gambar, confidence, pengguna_id
            )
            VALUES ((SELECT id FROM tanaman WHERE kode = ?), ?, ?, ?, ?)
        """, (plant, disease_id, image_name, confidence, user_id))
        conn.commit()
    finally:
        conn.close()


# ==========================================
# MEMBACA CONFIG, CLASS NAMES & MODEL CACHE
# ==========================================

def read_json(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=3)
def load_plant_model(plant_name):
    plant_dir = MODELS_DIR / plant_name
    config = read_json(plant_dir / "config.json")
    class_names = read_json(plant_dir / config["class_names_file"])
    model_path = plant_dir / config["model_file"]

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    return model, config, class_names


def preprocess_image(image, config):
    input_size = config.get("input_size", [160, 160])
    height = int(input_size[0])
    width = int(input_size[1])

    image = image.convert("RGB")
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    image_array = np.array(image, dtype=np.float32)

    preprocessing = config.get("preprocessing", "rescale_1_255")

    if preprocessing == "rescale_1_255":
        image_array = image_array / 255.0
    elif preprocessing == "raw_0_255":
        pass
    elif preprocessing == "mobilenet_v2":
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
    else:
        raise ValueError(f"Preprocessing tidak dikenal: {preprocessing}")

    return np.expand_dims(image_array, axis=0)


# ==========================================
# SCHEMA PYDANTIC
# ==========================================

class RegisterBody(BaseModel):
    nama: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=5, max_length=180)
    password: str = Field(min_length=8, max_length=128)


class LoginBody(BaseModel):
    email: str
    password: str


class AddressBody(BaseModel):
    nama_penerima: str = Field(min_length=2, max_length=100)
    telepon: str = Field(min_length=8, max_length=25)
    alamat_lengkap: str = Field(min_length=8, max_length=500)
    utama: bool = False


class CartBody(BaseModel):
    produk_kode: str
    jumlah: int = Field(ge=1, le=99)


class OrderBody(BaseModel):
    alamat_id: int
    metode_pembayaran: str = Field(pattern="^(COD|Transfer)$")


# ==========================================
# ENDPOINT UTAMA & PREDIKSI
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Tani Sehat API berjalan",
        "status": "online",
        "available_plants": AVAILABLE_PLANTS
    }


@app.get("/plants")
def get_plants():
    return {"plants": AVAILABLE_PLANTS}


@app.post("/predict")
async def predict(
    plant: str = Form(...),
    image: UploadFile = File(...),
    authorization: str | None = Header(default=None)
):
    plant = plant.strip().lower()

    if plant not in AVAILABLE_PLANTS:
        raise HTTPException(
            status_code=400,
            detail=f"Jenis tanaman '{plant}' tidak tersedia."
        )

    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="File gambar kosong.")

        try:
            pil_image = Image.open(io.BytesIO(image_bytes))
            pil_image.verify()
            pil_image = Image.open(io.BytesIO(image_bytes))
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="File bukan gambar valid (gunakan JPG, PNG, atau WEBP)."
            )

        model, config, class_names = load_plant_model(plant)
        processed_image = preprocess_image(pil_image, config)
        predictions = model.predict(processed_image, verbose=0)
        probabilities = np.asarray(predictions[0]).reshape(-1)

        if len(probabilities) != len(class_names):
            raise ValueError("Jumlah output model tidak sama dengan jumlah kelas.")

        predicted_index = int(np.argmax(probabilities))
        predicted_class = class_names[predicted_index]
        confidence = float(probabilities[predicted_index])

        disease_info = get_disease_info(plant, predicted_class)
        if disease_info is None:
            raise HTTPException(
                status_code=500,
                detail=f"Data kelas '{predicted_class}' untuk '{plant}' belum ada di database."
            )

        prediction_user_id = authenticated_user(authorization) if authorization else None
        save_prediction(
            plant=plant,
            disease_id=disease_info["id"],
            image_name=Path(image.filename or "gambar").name,
            confidence=confidence,
            user_id=prediction_user_id
        )

        return {
            "success": True,
            "plant": plant,
            "predicted_class": predicted_class,
            "disease_name": disease_info["nama_penyakit"],
            "condition": disease_info["kondisi"],
            "symptoms": disease_info["gejala"],
            "cause": disease_info["penyebab"],
            "description": disease_info["deskripsi"],
            "handling": disease_info["handling"],
            "recommended_products": disease_info["recommended_products"],
            "confidence": round(confidence * 100, 2),
            "message": "Prediksi berhasil dan riwayat telah disimpan."
        }

    except HTTPException:
        raise
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat prediksi: {str(error)}")


@app.get("/history")
def get_prediction_history(authorization: str | None = Header(default=None)):
    user_id = authenticated_user(authorization) if authorization else None
    conn = get_db_connection()
    try:
        results = conn.execute("""
            SELECT
                riwayat_prediksi.id,
                tanaman.nama AS nama_tanaman,
                penyakit.nama_penyakit,
                penyakit.kondisi,
                penyakit.gejala,
                penyakit.penyebab,
                riwayat_prediksi.nama_gambar,
                ROUND(riwayat_prediksi.confidence * 100, 2) AS confidence,
                riwayat_prediksi.waktu
            FROM riwayat_prediksi
            JOIN tanaman ON riwayat_prediksi.tanaman_id = tanaman.id
            LEFT JOIN penyakit ON riwayat_prediksi.penyakit_id = penyakit.id
            WHERE riwayat_prediksi.pengguna_id IS ?
            ORDER BY riwayat_prediksi.waktu DESC
        """, (user_id,)).fetchall()

        return {
            "success": True,
            "total": len(results),
            "history": [dict(row) for row in results]
        }
    finally:
        conn.close()


# ==========================================
# API KATALOG, AKUN, ALAMAT, KERANJANG, PESANAN
# ==========================================

@app.get("/health/db")
def database_health():
    conn = get_db_connection()
    try:
        return {
            "success": True,
            "plants": [dict(r) for r in conn.execute("SELECT kode,nama FROM tanaman ORDER BY id")],
            "disease_classes": conn.execute("SELECT COUNT(*) FROM penyakit").fetchone()[0],
            "products": conn.execute("SELECT COUNT(*) FROM produk WHERE aktif=1").fetchone()[0],
            "handling_steps": conn.execute("SELECT COUNT(*) FROM penanganan").fetchone()[0],
            "history": conn.execute("SELECT COUNT(*) FROM riwayat_prediksi").fetchone()[0],
        }
    finally:
        conn.close()


@app.get("/diseases")
def list_diseases(plant: Optional[str] = None):
    conn = get_db_connection()
    try:
        sql = """SELECT p.id, t.kode AS plant_code, t.nama AS plant_name,
                 p.class_index, p.class_name, p.nama_penyakit, p.kondisi,
                 p.gejala, p.penyebab, p.deskripsi
                 FROM penyakit p JOIN tanaman t ON t.id=p.tanaman_id"""
        params = ()
        if plant:
            sql += " WHERE t.kode=?"
            params = (plant.strip().lower(),)
        sql += " ORDER BY t.id,p.class_index"
        rows = conn.execute(sql, params).fetchall()
        return {"success": True, "total": len(rows), "diseases": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.get("/diseases/{disease_id}")
def disease_detail(disease_id: int):
    conn = get_db_connection()
    try:
        row = conn.execute("""SELECT p.*,t.kode AS plant_code,t.nama AS plant_name
          FROM penyakit p JOIN tanaman t ON t.id=p.tanaman_id WHERE p.id=?""", (disease_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Data penyakit tidak ditemukan.")
        result = dict(row)
        result["handling"] = [r[0] for r in conn.execute(
            "SELECT langkah FROM penanganan WHERE penyakit_id=? ORDER BY urutan,id", (disease_id,))]
        result["recommended_products"] = [dict(r) for r in conn.execute("""SELECT pr.kode,pr.nama,pr.kategori,
          pr.harga,pr.harga_promo,pr.stok,pp.catatan FROM penyakit_produk pp
          JOIN produk pr ON pr.kode=pp.produk_kode WHERE pp.penyakit_id=? AND pr.aktif=1""", (disease_id,))]
        return {"success": True, "disease": result}
    finally:
        conn.close()


@app.get("/products")
def list_products(category: Optional[str] = None, include_out_of_stock: bool = True):
    conn = get_db_connection()
    try:
        sql = "SELECT * FROM produk WHERE aktif=1"
        params = []
        if category:
            sql += " AND kategori=?"
            params.append(category)
        if not include_out_of_stock:
            sql += " AND stok>0"
        sql += " ORDER BY kode"
        rows = conn.execute(sql, params).fetchall()
        return {"success": True, "total": len(rows), "products": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.get("/products/{product_code}")
def product_detail(product_code: str):
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM produk WHERE kode=? AND aktif=1", (product_code,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Produk tidak ditemukan.")
        return {"success": True, "product": dict(row)}
    finally:
        conn.close()


@app.post("/auth/register", status_code=201)
def register_user(body: RegisterBody):
    email = body.email.strip().lower()
    conn = get_db_connection()
    try:
        cur = conn.execute("INSERT INTO pengguna(nama,email,password_hash) VALUES(?,?,?)",
                           (body.nama.strip(), email, hash_password(body.password)))
        user_id = cur.lastrowid
        conn.execute("INSERT INTO keranjang(pengguna_id) VALUES(?)", (user_id,))
        conn.commit()
        return {"success": True, "token": create_token(user_id),
                "user": {"id": user_id, "nama": body.nama.strip(), "email": email}}
    except sqlite3.IntegrityError:
        conn.rollback()
        raise HTTPException(status_code=409, detail="Email sudah terdaftar.")
    finally:
        conn.close()


@app.post("/auth/login")
def login_user(body: LoginBody):
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM pengguna WHERE email=? COLLATE NOCASE AND aktif=1",
                           (body.email.strip(),)).fetchone()
        if not row or not verify_password(body.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Email atau password salah.")
        return {"success": True, "token": create_token(row["id"]),
                "user": {"id": row["id"], "nama": row["nama"], "email": row["email"]}}
    finally:
        conn.close()


@app.get("/auth/me")
def current_user(authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT id,nama,email,dibuat_pada FROM pengguna WHERE id=? AND aktif=1", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Pengguna tidak ditemukan.")
        return {"success": True, "user": dict(row)}
    finally:
        conn.close()


@app.get("/addresses")
def get_addresses(authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM alamat WHERE pengguna_id=? ORDER BY utama DESC,id DESC", (user_id,)).fetchall()
        return {"success": True, "addresses": [dict(r) for r in rows]}
    finally:
        conn.close()


@app.post("/addresses", status_code=201)
def create_address(body: AddressBody, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        if body.utama:
            conn.execute("UPDATE alamat SET utama=0 WHERE pengguna_id=?", (user_id,))
        cur = conn.execute("INSERT INTO alamat(pengguna_id,nama_penerima,telepon,alamat_lengkap,utama) VALUES(?,?,?,?,?)",
                           (user_id, body.nama_penerima, body.telepon, body.alamat_lengkap, int(body.utama)))
        conn.commit()
        return {"success": True, "address_id": cur.lastrowid}
    finally:
        conn.close()


@app.put("/addresses/{address_id}")
def update_address(address_id: int, body: AddressBody, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        if body.utama:
            conn.execute("UPDATE alamat SET utama=0 WHERE pengguna_id=?", (user_id,))
        cur = conn.execute("UPDATE alamat SET nama_penerima=?,telepon=?,alamat_lengkap=?,utama=? WHERE id=? AND pengguna_id=?",
            (body.nama_penerima, body.telepon, body.alamat_lengkap, int(body.utama), address_id, user_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alamat tidak ditemukan.")
        conn.commit()
        return {"success": True, "message": "Alamat diperbarui."}
    finally:
        conn.close()


@app.delete("/addresses/{address_id}")
def delete_address(address_id: int, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        cur = conn.execute("DELETE FROM alamat WHERE id=? AND pengguna_id=?", (address_id, user_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alamat tidak ditemukan.")
        conn.commit()
        return {"success": True, "message": "Alamat dihapus."}
    finally:
        conn.close()


@app.get("/cart")
def get_cart(authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        conn.execute("INSERT OR IGNORE INTO keranjang(pengguna_id) VALUES(?)", (user_id,))
        cart = conn.execute("SELECT id FROM keranjang WHERE pengguna_id=?", (user_id,)).fetchone()["id"]
        rows = conn.execute("""SELECT p.kode,p.nama,p.kategori,p.harga,p.harga_promo,p.stok,ki.jumlah
          FROM keranjang_item ki JOIN produk p ON p.kode=ki.produk_kode WHERE ki.keranjang_id=? ORDER BY p.kode""", (cart,)).fetchall()
        items = [dict(r) for r in rows]
        subtotal = sum((r["harga_promo"] if r["harga_promo"] is not None else r["harga"]) * r["jumlah"] for r in items)
        conn.commit()
        return {"success": True, "items": items, "subtotal": subtotal, "ongkir": SHIPPING_COST if items else 0,
                "total": subtotal + (SHIPPING_COST if items else 0)}
    finally:
        conn.close()


@app.post("/cart/items")
def add_cart_item(body: CartBody, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        product = conn.execute("SELECT stok,aktif FROM produk WHERE kode=?", (body.produk_kode,)).fetchone()
        if not product or not product["aktif"]:
            raise HTTPException(status_code=404, detail="Produk tidak ditemukan.")
        conn.execute("INSERT OR IGNORE INTO keranjang(pengguna_id) VALUES(?)", (user_id,))
        cart_id = conn.execute("SELECT id FROM keranjang WHERE pengguna_id=?", (user_id,)).fetchone()["id"]
        current = conn.execute("SELECT jumlah FROM keranjang_item WHERE keranjang_id=? AND produk_kode=?", (cart_id, body.produk_kode)).fetchone()
        new_qty = body.jumlah + (current["jumlah"] if current else 0)
        if product["stok"] < new_qty:
            raise HTTPException(status_code=409, detail=f"Stok tersedia {product['stok']}.")
        conn.execute("""INSERT INTO keranjang_item(keranjang_id,produk_kode,jumlah) VALUES(?,?,?)
          ON CONFLICT(keranjang_id,produk_kode) DO UPDATE SET jumlah=excluded.jumlah""", (cart_id, body.produk_kode, new_qty))
        conn.commit()
        return {"success": True, "message": "Keranjang diperbarui."}
    finally:
        conn.close()


@app.put("/cart/items/{product_code}")
def update_cart_item(product_code: str, body: CartBody, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        cart = conn.execute("SELECT id FROM keranjang WHERE pengguna_id=?", (user_id,)).fetchone()
        if not cart:
            raise HTTPException(status_code=404, detail="Keranjang tidak ditemukan.")
        product = conn.execute("SELECT stok,aktif FROM produk WHERE kode=?", (product_code,)).fetchone()
        if not product or not product["aktif"]:
            raise HTTPException(status_code=404, detail="Produk tidak ditemukan.")
        if product["stok"] < body.jumlah:
            raise HTTPException(status_code=409, detail=f"Stok tersedia {product['stok']}.")
        cur = conn.execute("UPDATE keranjang_item SET jumlah=? WHERE keranjang_id=? AND produk_kode=?",
                           (body.jumlah, cart["id"], product_code))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Item keranjang tidak ditemukan.")
        conn.commit()
        return {"success": True, "message": "Jumlah item diperbarui."}
    finally:
        conn.close()


@app.delete("/cart/items/{product_code}")
def remove_cart_item(product_code: str, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM keranjang_item WHERE produk_kode=? AND keranjang_id=(SELECT id FROM keranjang WHERE pengguna_id=?)",
                     (product_code, user_id))
        conn.commit()
        return {"success": True, "message": "Item dihapus dari keranjang."}
    finally:
        conn.close()


@app.post("/orders", status_code=201)
def create_order(body: OrderBody, authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        address = conn.execute("SELECT * FROM alamat WHERE id=? AND pengguna_id=?", (body.alamat_id, user_id)).fetchone()
        if not address:
            raise HTTPException(status_code=404, detail="Alamat pengiriman tidak ditemukan.")
        cart = conn.execute("SELECT id FROM keranjang WHERE pengguna_id=?", (user_id,)).fetchone()
        if not cart:
            raise HTTPException(status_code=400, detail="Keranjang kosong.")
        items = conn.execute("""SELECT p.kode,p.nama,p.harga,p.harga_promo,p.stok,ki.jumlah
          FROM keranjang_item ki JOIN produk p ON p.kode=ki.produk_kode WHERE ki.keranjang_id=?""", (cart["id"],)).fetchall()
        if not items:
            raise HTTPException(status_code=400, detail="Keranjang kosong.")
        subtotal = 0
        for item in items:
            if item["stok"] < item["jumlah"]:
                raise HTTPException(status_code=409, detail=f"Stok {item['nama']} tidak mencukupi.")
            price = item["harga_promo"] if item["harga_promo"] is not None else item["harga"]
            subtotal += price * item["jumlah"]
        shipping = SHIPPING_COST
        total = subtotal + shipping
        order_no = "TS-" + datetime.now().strftime("%y%m%d%H%M%S") + secrets.token_hex(2).upper()
        address_snapshot = f"{address['nama_penerima']} | {address['telepon']} | {address['alamat_lengkap']}"
        status = "Diproses" if body.metode_pembayaran == "COD" else "Menunggu Pembayaran"
        cur = conn.execute("""INSERT INTO pesanan(nomor,pengguna_id,status,metode_pembayaran,alamat_snapshot,subtotal,ongkir,total)
          VALUES(?,?,?,?,?,?,?,?)""", (order_no,user_id,status,body.metode_pembayaran,address_snapshot,subtotal,shipping,total))
        order_id = cur.lastrowid
        for item in items:
            price = item["harga_promo"] if item["harga_promo"] is not None else item["harga"]
            conn.execute("INSERT INTO detail_pesanan(pesanan_id,produk_kode,nama_produk,harga_satuan,jumlah,subtotal) VALUES(?,?,?,?,?,?)",
                         (order_id,item["kode"],item["nama"],price,item["jumlah"],price*item["jumlah"]))
            conn.execute("UPDATE produk SET stok=stok-?,diperbarui_pada=CURRENT_TIMESTAMP WHERE kode=?", (item["jumlah"],item["kode"]))
        conn.execute("INSERT INTO pembayaran(pesanan_id,metode,status) VALUES(?,?,?)", (order_id,body.metode_pembayaran,"Menunggu" if body.metode_pembayaran != "COD" else "Bayar saat diterima"))
        conn.execute("DELETE FROM keranjang_item WHERE keranjang_id=?", (cart["id"],))
        conn.commit()
        return {"success": True, "order_id": order_id, "nomor": order_no, "status": status,
                "subtotal": subtotal, "ongkir": shipping, "total": total}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@app.get("/orders")
def get_orders(authorization: Optional[str] = Header(None)):
    user_id = authenticated_user(authorization)
    conn = get_db_connection()
    try:
        orders = conn.execute("SELECT * FROM pesanan WHERE pengguna_id=? ORDER BY dibuat_pada DESC,id DESC", (user_id,)).fetchall()
        output = []
        for order in orders:
            data = dict(order)
            data["items"] = [dict(r) for r in conn.execute("SELECT * FROM detail_pesanan WHERE pesanan_id=?", (order["id"],))]
            output.append(data)
        return {"success": True, "total": len(output), "orders": output}
    finally:
        conn.close()


# ==========================================
# MENJALANKAN SERVER
# ==========================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )