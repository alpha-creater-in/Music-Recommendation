import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- FILES ----------------
HISTORY_FILE = "user_history.csv"
FAV_FILE = "user_favorites.csv"

# ---------------- LOAD DATA ----------------
df = pd.read_csv("musicrecommendationdataset.csv")
song_vectors = joblib.load("song_vectors.pkl")  # ✅ use joblib to load numpy array

# ---------------- SESSION STATE ----------------
if "currently_playing" not in st.session_state:
    st.session_state.currently_playing = None

# ---------------- SAVE HISTORY (NO DUPLICATES) ----------------
def save_to_history(song_name, artist):
    new_entry = pd.DataFrame([{"Song_Name": song_name, "Artist": artist}])

    if os.path.exists(HISTORY_FILE):
        existing = pd.read_csv(HISTORY_FILE)
        # Remove duplicate if exists
        existing = existing[existing["Song_Name"] != song_name]
        # Add to top
        updated = pd.concat([new_entry, existing], ignore_index=True)
    else:
        updated = new_entry

    updated.to_csv(HISTORY_FILE, index=False)

# ---------------- SAVE FAVOURITES ----------------
def save_to_favorites(song_name, artist):
    new_entry = pd.DataFrame([{"Song_Name": song_name, "Artist": artist}])

    if os.path.exists(FAV_FILE):
        existing = pd.read_csv(FAV_FILE)
        if song_name not in existing["Song_Name"].values:
            updated = pd.concat([existing, new_entry], ignore_index=True)
            updated.to_csv(FAV_FILE, index=False)
    else:
        new_entry.to_csv(FAV_FILE, index=False)

# ---------------- RECOMMEND FUNCTION ----------------
def recommend_song(selected_song):
    idx = df[df["Song_Name"] == selected_song].index[0]
    similarity_scores = cosine_similarity(song_vectors[idx], song_vectors)[0]

    temp_df = df.copy()
    temp_df["score"] = similarity_scores
    temp_df = temp_df.sort_values(by="score", ascending=False)

    # Ensure selected song is first
    selected_row = temp_df[temp_df["Song_Name"] == selected_song]
    remaining = temp_df[temp_df["Song_Name"] != selected_song]

    final_df = pd.concat([selected_row, remaining])
    return final_df[["Song_Name", "Artist"]].head(10)

# ---------------- UI ----------------
st.set_page_config(page_title="Music Recommendation", layout="wide")
st.title("🎵 Music Recommendation Engine")

tab1, tab2, tab3 = st.tabs(["🏠 Home", "🕒 History", "❤️ Favourites"])

# ================= HOME TAB =================
with tab1:
    selected_song = st.selectbox("Search Song", df["Song_Name"].values)

    if selected_song:
        recommendations = recommend_song(selected_song)

        for i, row in recommendations.iterrows():
            col1, col2, col3 = st.columns([6,1,1])

            # Song Card
            with col1:
                st.markdown(
                    f"<div style='border:2px solid red; padding:10px; border-radius:10px;'>"
                    f"<b>{row['Song_Name']}</b><br>{row['Artist']}</div>",
                    unsafe_allow_html=True
                )

            # Play / Pause Toggle
            with col2:
                is_playing = st.session_state.currently_playing == row["Song_Name"]

                if is_playing:
                    if st.button("⏸", key=f"pause_{i}"):
                        st.session_state.currently_playing = None
                        st.rerun()
                else:
                    if st.button("▶", key=f"play_{i}"):
                        st.session_state.currently_playing = row["Song_Name"]
                        save_to_history(row["Song_Name"], row["Artist"])
                        st.rerun()

            # Favourite Button
            with col3:
                if st.button("❤️", key=f"fav_{i}"):
                    save_to_favorites(row["Song_Name"], row["Artist"])
                    st.success("Added to favourites")

# ================= HISTORY TAB =================
with tab2:
    st.subheader("Recently Played")

    if os.path.exists(HISTORY_FILE):
        history_df = pd.read_csv(HISTORY_FILE)

        for i, row in history_df.iterrows():
            col1, col2 = st.columns([6,1])

            with col1:
                st.write(f"🎵 {row['Song_Name']} - {row['Artist']}")

            with col2:
                if st.button("❌", key=f"delete_hist_{i}"):
                    history_df = history_df.drop(i)
                    history_df.to_csv(HISTORY_FILE, index=False)
                    st.rerun()
    else:
        st.write("No history available.")

# ================= FAVOURITES TAB =================
with tab3:
    st.subheader("Your Favourite Songs")

    if os.path.exists(FAV_FILE):
        fav_df = pd.read_csv(FAV_FILE)

        for i, row in fav_df.iterrows():
            col1, col2 = st.columns([6,1])

            with col1:
                st.write(f"❤️ {row['Song_Name']} - {row['Artist']}")

            with col2:
                if st.button("❌", key=f"delete_fav_{i}"):
                    fav_df = fav_df.drop(i)
                    fav_df.to_csv(FAV_FILE, index=False)
                    st.rerun()
    else:
        st.write("No favourites added yet.")