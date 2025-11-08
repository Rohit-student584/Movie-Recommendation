import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import ast
import nltk
from nltk.stem.porter import PorterStemmer
import pickle
from sklearn.metrics.pairwise import cosine_similarity
movies=pd.read_csv("C:\\Users\\ROHIT MUKHERJEE\\OneDrive\\Desktop\\Datasets\\tmdb_5000_movies.csv")
credits=pd.read_csv("C:\\Users\\ROHIT MUKHERJEE\\OneDrive\\Desktop\\Datasets\\tmdb_5000_credits.csv")


pd.set_option('display.max_columns', None)
movies=movies.merge(credits,on='title')


movies=movies[['genres','movie_id','keywords','overview','title','cast','crew']]
cv=CountVectorizer(max_features=5000,stop_words='english')
ps=PorterStemmer()
movies.dropna(inplace=True)


def convert(obj):
    L=[]
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres']=movies['genres'].apply(convert)



movies['keywords']=movies['keywords'].apply(convert)


def convert3(obj):
    L=[]
    counter=0
    for i in ast.literal_eval(obj):
        if(counter!=3):
            L.append(i['name'])
            counter=counter+1
        else:
            break
    return L

movies['cast']=movies['cast'].apply(convert3)

def fetch_director(obj):
    L=[]
    for i in ast.literal_eval(obj):
        if(i['job']=='Director'):
            L.append(i['name'])
            break
    return L

movies['crew']=movies['crew'].apply(fetch_director)

movies['overview']=movies['overview'].apply(lambda x:x.split())
# For removing space
movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])

movies['tag']=movies['overview'] +movies['genres'] + movies['cast'] + movies['crew'] + movies['keywords'] 
new_df=movies[['title','movie_id','tag']]
new_df['tag']=new_df['tag'].apply(lambda x:" ".join(x))

new_df['tag']=new_df['tag'].apply(lambda x:x.lower())
# print(new_df.head())

vectors=cv.fit_transform(new_df['tag']).toarray()

# print(vectors)

def stem(text):
    y=[]
    
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

new_df['tag']=new_df['tag'].apply(stem)

vectors=cv.fit_transform(new_df['tag']).toarray()

similarity=cosine_similarity(vectors)

def recommandation(movie):
    movie_index=new_df[new_df['title']==movie].index[0]
    distances=similarity[movie_index]
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    
    for i in movies_list:
        print(new_df.iloc[i[0]].title)


recommandation('Avatar')

# pickle.dump(new_df,open('movies.pkl','wb'))
pickle.dump(similarity,open('similarity.pkl','wb'))


