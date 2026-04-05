import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(
    page_title="Market Basket Analysis - Web Demo",
    page_icon="🛒",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"
META_PATH = BASE_DIR / "models" / "summary.json"

st.markdown("""
<style>
.main {background: linear-gradient(180deg, #fffdf7 0%, #fff 50%, #f8fbff 100%);}
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.hero-box {
    background: linear-gradient(135deg, #fff4d6 0%, #ffe7c2 45%, #ffd3d3 100%);
    border-radius: 22px; padding: 26px 28px; border: 1px solid rgba(0,0,0,0.06);
    box-shadow: 0 8px 24px rgba(0,0,0,0.06); margin-bottom: 18px;
}
.metric-card, .section-card {
    background: white; border-radius: 18px; padding: 18px; border: 1px solid #ececec;
    box-shadow: 0 4px 18px rgba(0,0,0,0.04); margin-bottom: 14px;
}
.product-card {
    background: linear-gradient(180deg, #ffffff 0%, #fff8f1 100%);
    border: 1px solid #f0e4d7; border-radius: 18px; padding: 16px; min-height: 170px;
    box-shadow: 0 6px 16px rgba(0,0,0,0.04);
}
.rec-card {
    background: linear-gradient(180deg, #f7fbff 0%, #ffffff 100%);
    border: 1px solid #dceeff; border-radius: 16px; padding: 14px 16px; margin-bottom: 10px;
}
.badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    background: #fff1cc; border: 1px solid #ffe3a0; font-size: 12px; margin-right: 6px;
}
.small-note {color: #666; font-size: 14px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_summary() -> dict:
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def build_basket_matrix(df: pd.DataFrame) -> pd.DataFrame:
    basket = (
        df.assign(value=1)
        .pivot_table(
            index="transaction_id",
            columns="product_name",
            values="value",
            aggfunc="max",
            fill_value=0
        )
    )
    return basket.astype(bool)

@st.cache_data
def run_market_basket(basket_df: pd.DataFrame, min_support: float, min_confidence: float, min_lift: float):
    frequent_itemsets = apriori(basket_df, min_support=min_support, use_colnames=True)
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()

    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return frequent_itemsets, rules

    rules = rules[rules["lift"] >= min_lift].copy()
    if not rules.empty:
        rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
        rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
        rules["rule_label"] = rules["antecedents_str"] + " → " + rules["consequents_str"]
        rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    return frequent_itemsets, rules

@st.cache_data
def product_frequency(df: pd.DataFrame) -> pd.DataFrame:
    freq = df["product_name"].value_counts().reset_index()
    freq.columns = ["product_name", "count"]
    return freq

@st.cache_data
def transaction_sizes(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("transaction_id")["product_name"].count().reset_index(name="items_per_transaction")

def hero():
    st.markdown("""
    <div class="hero-box">
        <div style="font-size: 40px; font-weight: 800; margin-bottom: 6px;">🛒 Tối ưu hóa giỏ hàng bằng Market Basket Analysis</div>
        <div style="font-size: 18px; margin-bottom: 12px;">
            Phân tích các sản phẩm thường được mua cùng nhau để tối ưu bố trí kệ hàng,
            tăng giá trị đơn hàng và xây dựng khu vực gợi ý mua kèm trên website thương mại điện tử.
        </div>
        <div>
            <span class="badge">Association Rules</span>
            <span class="badge">Support</span>
            <span class="badge">Confidence</span>
            <span class="badge">Lift</span>
            <span class="badge">Cross-sell</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def page_intro(df: pd.DataFrame, summary: dict):
    hero()
    sizes = transaction_sizes(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><h4>📦 Số giao dịch</h4><h2>{summary["so_giao_dich"]}</h2><div class="small-note">Dữ liệu giao dịch mô phỏng</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h4>🧾 Số dòng dữ liệu</h4><h2>{summary["so_dong_du_lieu"]}</h2><div class="small-note">Tổng số dòng trong transactions.csv</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h4>🧺 Số sản phẩm</h4><h2>{summary["so_san_pham_khac_nhau"]}</h2><div class="small-note">Số mặt hàng khác nhau</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h4>🔥 Sản phẩm nổi bật</h4><h2>{summary["san_pham_noi_bat"]}</h2><div class="small-note">Xuất hiện nhiều trong giỏ hàng</div></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card">
        <h4>1. Đồng bộ với yêu cầu dữ liệu của đề tài</h4>
        <p>
        Ứng dụng sử dụng bộ dữ liệu giao dịch mô phỏng với quy mô lớn hơn để việc khai phá luật kết hợp ổn định hơn,
        đồng thời giúp các gợi ý mua kèm trên website rõ ràng và thực tế hơn. Dữ liệu được lưu dưới dạng
        <b>transaction_id</b> và <b>product_name</b>, sau đó được chuyển sang ma trận giao dịch để áp dụng thuật toán Apriori.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 2. Dữ liệu giao dịch mẫu")
    st.dataframe(df.head(30), use_container_width=True)

    freq = product_frequency(df).head(12)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Top sản phẩm xuất hiện nhiều nhất")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(freq["product_name"], freq["count"])
        ax.set_ylabel("Số lần xuất hiện")
        ax.set_title("Top 12 sản phẩm")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Phân bố số sản phẩm trong mỗi giao dịch")
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.hist(sizes["items_per_transaction"], bins=10)
        ax2.set_xlabel("Số sản phẩm / giao dịch")
        ax2.set_ylabel("Tần suất")
        ax2.set_title("Kích thước giỏ hàng")
        st.pyplot(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

def page_analysis(df: pd.DataFrame):
    hero()
    st.markdown("### 📊 Phân tích luật kết hợp")
    basket_df = build_basket_matrix(df)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("#### Tùy chỉnh ngưỡng phân tích")
    c1, c2, c3 = st.columns(3)
    with c1:
        min_support = st.slider("Min Support", 0.01, 0.30, 0.02, 0.01)
    with c2:
        min_confidence = st.slider("Min Confidence", 0.10, 1.00, 0.35, 0.05)
    with c3:
        min_lift = st.slider("Min Lift", 1.00, 5.00, 1.10, 0.10)
    st.markdown('</div>', unsafe_allow_html=True)

    frequent_itemsets, rules = run_market_basket(basket_df, min_support, min_confidence, min_lift)

    col_a, col_b = st.columns([1.05, 0.95])
    with col_a:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Frequent Itemsets")
        if frequent_itemsets.empty:
            st.warning("Không tìm thấy itemset phù hợp với ngưỡng hiện tại.")
        else:
            fi = frequent_itemsets.copy()
            fi["itemsets"] = fi["itemsets"].apply(lambda x: ", ".join(sorted(list(x))))
            st.dataframe(fi.sort_values("support", ascending=False).head(25), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Ý nghĩa thực tế")
        st.write("""
        - Support cao: nhóm sản phẩm xuất hiện thường xuyên.
        - Confidence cao: xác suất khách mua B khi đã mua A.
        - Lift cao: mối liên kết mạnh hơn mức ngẫu nhiên.
        """)
        st.success("Ví dụ: nếu luật 'Bia → Lạc rang' có confidence và lift cao, website nên hiển thị gợi ý mua kèm ngay trong trang sản phẩm.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("#### Association Rules")
    if rules.empty:
        st.warning("Không tìm thấy luật kết hợp phù hợp. Hãy giảm ngưỡng support/confidence/lift.")
    else:
        show_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
        st.dataframe(rules[show_cols].head(25), use_container_width=True)

        top_rules = rules.head(10)
        fig3, ax3 = plt.subplots(figsize=(12, 4))
        labels = [f"{a} → {b}" for a, b in zip(top_rules["antecedents_str"], top_rules["consequents_str"])]
        ax3.bar(labels, top_rules["lift"])
        ax3.set_title("Top 10 luật kết hợp theo Lift")
        ax3.set_ylabel("Lift")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig3)
    st.markdown('</div>', unsafe_allow_html=True)

def render_product_tile(title: str, emoji: str, subtitle: str, price: str):
    st.markdown(
        f"""
        <div class="product-card">
            <div style="font-size: 38px;">{emoji}</div>
            <div style="font-size: 20px; font-weight: 700; margin-top: 6px;">{title}</div>
            <div class="small-note" style="margin: 6px 0 12px 0;">{subtitle}</div>
            <div style="font-size: 18px; font-weight: 700; color: #d9485f;">{price}</div>
            <div style="margin-top: 12px;">
                <span class="badge">Mua nhiều</span>
                <span class="badge">Gợi ý kèm</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def page_web_demo(df: pd.DataFrame):
    hero()
    st.markdown("### 🌐 Mô phỏng giao diện website bán hàng")

    basket_df = build_basket_matrix(df)
    _, rules = run_market_basket(basket_df, 0.02, 0.35, 1.10)
    products = sorted(df["product_name"].unique().tolist())
    selected = st.selectbox("Chọn sản phẩm chính để xem trang chi tiết", products)

    emoji_map = {
        "Bia": "🍺", "Khoai tay chien": "🍟", "Lac rang": "🥜", "Xuc xich": "🌭",
        "Nuoc ngot": "🥤", "Banh quy": "🍪", "Sua": "🥛", "Ngu coc": "🥣",
        "Mi goi": "🍜", "Trung": "🥚", "Banh mi": "🥖", "Pho mai": "🧀",
        "Ca phe": "☕", "Duong": "🍬", "Tra sua dong chai": "🧋", "Giay an": "🧻",
        "Khan uot": "🧴", "Mi y": "🍝", "Sot ca chua": "🍅", "Thit nguoi xong khoi": "🥓",
        "Ga ran dong lanh": "🍗", "Kem": "🍨", "Socola": "🍫", "Nuoc suoi": "💧",
        "Bap rang": "🍿", "Bo": "🧈", "Mut dau": "🍓", "Sua chua": "🍶",
        "Snack rong bien": "🍘", "Pho xao goi san": "🥡", "Ca hop": "🐟", "Com hop": "🍱",
        "Nuoc ep cam": "🍊", "Chanh tuoi": "🍋", "Banh trang": "🥟", "Pho bo goi": "🍲",
        "Mi tron dong hop": "🥫", "Tra xanh": "🍵", "Sua hat": "🥜", "Hat dieu": "🌰"
    }
    top_freq = product_frequency(df).set_index("product_name")["count"].to_dict()

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        render_product_tile(
            selected,
            emoji_map.get(selected, "🛒"),
            "Sản phẩm đang được khách hàng xem trên website bán hàng.",
            f"{25000 + (top_freq.get(selected, 1) * 45):,} đ".replace(",", ".")
        )
        st.markdown("""
        <div style="margin-top: 16px;">
            <button style="padding: 10px 16px; border: none; border-radius: 10px; background: #ff4b4b; color: white; font-weight: 700;">
                Thêm vào giỏ hàng
            </button>
            <button style="padding: 10px 16px; margin-left: 8px; border: 1px solid #ddd; border-radius: 10px; background: white;">
                Mua ngay
            </button>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### Khách hàng cũng thường mua kèm")
        matched = pd.DataFrame()
        if not rules.empty:
            matched = rules[rules["antecedents"].apply(lambda x: selected in x)].copy()
            if matched.empty:
                matched = rules[rules["consequents"].apply(lambda x: selected in x)].copy()
                if not matched.empty:
                    matched["goi_y"] = matched["antecedents_str"]
            else:
                matched["goi_y"] = matched["consequents_str"]

        if matched.empty:
            st.warning("Chưa có gợi ý phù hợp cho sản phẩm này.")
        else:
            recs = matched[["goi_y", "confidence", "lift", "support"]].drop_duplicates().head(6)
            for _, row in recs.iterrows():
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <div style="font-weight:700;font-size:18px;">{row['goi_y']}</div>
                        <div class="small-note" style="margin-top:4px;">
                            Confidence: <b>{row['confidence']:.2f}</b> |
                            Lift: <b>{row['lift']:.2f}</b> |
                            Support: <b>{row['support']:.2f}</b>
                        </div>
                        <div style="margin-top:8px;">
                            <span class="badge">Cross-sell</span>
                            <span class="badge">Website Suggestion</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)

def main():
    df = load_data()
    summary = load_summary()

    st.sidebar.markdown("## 🧭 Điều hướng ứng dụng")
    page = st.sidebar.radio(
        "Chọn trang",
        [
            "1. Giới thiệu bài toán",
            "2. Phân tích luật kết hợp",
            "3. Giao diện web mua kèm"
        ]
    )

    if page == "1. Giới thiệu bài toán":
        page_intro(df, summary)
    elif page == "2. Phân tích luật kết hợp":
        page_analysis(df)
    else:
        page_web_demo(df)

if __name__ == "__main__":
    main()
