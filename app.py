import streamlit as st
import pickle
st.title('Movie Recommender System')
movies=pickle.load(open('movies.pkl','rb'))
similarity=pickle.load(open('similarity.pkl','rb'))
def recommandation(movie):
     movie_index=movies[movies['title']==movie].index[0]
     distances=similarity[movie_index]
     movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
     recommandation_movie=[]
     for i in movies_list:
        recommandation_movie.append(movies.iloc[i[0]].title)
     return recommandation_movie
option = st.selectbox(
    "How would you like to be contacted?",
    (movies['title'].values)
)
if st.button("Recommanded"):
    recommandations=recommandation(option)
    for i in recommandations:
        st.write(i)
        
    

