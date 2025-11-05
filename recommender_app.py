import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

@st.cache_resource
def load_and_preprocess_data():
    
    books = pd.read_csv('Books.csv', sep=';', on_bad_lines='skip', encoding='latin-1')
    books.columns = ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher']

    ratings = pd.read_csv('Ratings.csv', sep=';', on_bad_lines='skip', encoding='latin-1')
    ratings.columns = ['User_ID', 'ISBN', 'Book_Rating']
    
    explicit_ratings = ratings[ratings['Book_Rating'] != 0]
    book_ratings = explicit_ratings.merge(books, on='ISBN')

    book_ratings['Book_Title'] = book_ratings['Book_Title'].str.strip()
    
    user_counts = book_ratings['User_ID'].value_counts()
    active_users = user_counts[user_counts >= 50].index
    filtered_ratings = book_ratings[book_ratings['User_ID'].isin(active_users)]

    book_counts = filtered_ratings['Book_Title'].value_counts()
    popular_books = book_counts[book_counts >= 10].index
    final_df = filtered_ratings[filtered_ratings['Book_Title'].isin(popular_books)]

    final_df.drop_duplicates(['User_ID', 'Book_Title'], inplace=True)

    if final_df.empty:
        raise Exception("The final dataset is empty after filtering. Try lowering the thresholds.")

    pt = final_df.pivot_table(index='Book_Title', columns='User_ID', values='Book_Rating')
    pt.fillna(0, inplace=True)

    similarity_scores = cosine_similarity(pt)
    
    return pt, similarity_scores, books

def recommend_collaborative(book_name, pt, similarity_scores, books_df, num_recommendations=6):
    
    clean_book_name = book_name.strip()
    
    try:
        index = pt.index.get_loc(clean_book_name)
    except KeyError:
        return f"Book '{clean_book_name}' not found in the refined dataset. Please select another title."

    similar_items = sorted(list(enumerate(similarity_scores[index])), 
                           key=lambda x: x[1], 
                           reverse=True)

    recommendation_indices = [i[0] for i in similar_items[1:num_recommendations + 1]]
    
    recommended_book_titles = pt.index[recommendation_indices].tolist()
    
    reco_details = []
    
    for title in recommended_book_titles:
        details = books_df[books_df['Book_Title'] == title].head(1)
        if not details.empty:
            year_val = details['Year_Of_Publication'].iloc[0]
            
            numeric_year = pd.to_numeric(year_val, errors='coerce')
            safe_year = int(numeric_year) if pd.notna(numeric_year) else 'N/A'
            
            reco_details.append({
                'Book': details['Book_Title'].iloc[0],
                'Author': details['Book_Author'].iloc[0],
                'Year': safe_year
            })
        
    return reco_details

def main():
    
    st.set_page_config(layout="centered", page_title="Book Recommender")
    st.title("📚 Collaborative Book Recommendation System")

    with st.spinner('Loading and building model (This may take a moment for the first time)...'):
        try:
            pt, similarity_scores, books = load_and_preprocess_data()
        except FileNotFoundError:
            st.error("Error: Dataset files not found. Ensure **Books.csv**, **Ratings.csv**, and **Users.csv** are in the same folder.")
            return
        except Exception as e:
            st.error(f"An error occurred during data processing. Error: {e}")
            return

    book_list = sorted(pt.index.tolist())

    st.markdown("---")
    
    selected_book = st.selectbox(
        'Select a book you liked to get similar recommendations:',
        book_list
    )

    if st.button('Get Recommendations', use_container_width=True):
        
        st.subheader(f"Recommendations for: **{selected_book}**")
        
        with st.spinner('Finding best matches...'):
            recommendations = recommend_collaborative(selected_book, pt, similarity_scores, books)
        
        if isinstance(recommendations, str):
            st.warning(recommendations)
            return

        cols = st.columns(3)
        for i, reco in enumerate(recommendations):
            with cols[i % 3]:
                st.markdown(f"**{i+1}. {reco['Book']}**")
                st.markdown(f"*{reco['Author']}*")
                st.caption(f"Year: {reco['Year']}")
                st.markdown("---")

if __name__ == '__main__':
    main()