"""
ALMA Student–LLM Collaboration Analysis

This script extracts interpretable indicators from student–LLM interaction logs
and final essays. It focuses on engagement, interaction behavior, dependency,
prompt evolution, task alignment, semantic similarity, and interaction profiles
to characterize collaboration quality.

The analysis combines simple feature engineering with two light machine-learning
elements:
1. Sentence embeddings, to measure semantic similarity between LLM responses and essays.
2. KMeans clustering, to group students into broader interaction-style patterns.
"""

# If needed in Colab, install sentence-transformers automatically
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    import sys
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"])
    from sentence_transformers import SentenceTransformer

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler as SC

# ---------------------------
# LOAD DATA
# ---------------------------

"""The following commands require the address of the data set to be specified."""

ess = pd.read_csv(r"C:\Users\...\alma_essays_sample.csv")
conv = pd.read_csv(r"C:\Users\...\alma_conversations_sample.csv")

#print(conv.head()) #It outputs the first 5 lines of a data frame.
#print('**********')
#print('**********')

#print(conv.isnull().sum())
#The command '.isnull()' checks whether a numeric value is missing in a cell of a column (as a feature vector).
#print('**********')
#print('**********')

#print(conv.shape) #It prints the size of the data frame.
#print(conv.shape[0])
#print(conv.shape[1])
#print('**********')
#print('**********')

print('Conversation_Col.; \n\n %s' %(conv.columns)) #It returns the column titles of a data frame.
print('\n')
print('Essay_Col.; \n\n %s' %(ess.columns))
print('\n')
print('**********')
print('**********')

#print(conv)
#print(conv.iloc[[0]]) #It outputs a complete row, [0], of a data frame. 
#print(conv.student_id) #It outputs a complete column, 'student_id', of a data frame. 
#print(type(conv.timestamp))
#print(conv.timestamp[0])
#print(conv.values) #'dframe.values' returns data frame as an array.
print('**********')
print('**********')

# ---------------------------
# CLEAN TIMESTAMP
# ---------------------------

def time_to_seconds(t):
    try:
        m, s = str(t).split(':')
        return int(m) * 60 + float(s)
    except:
        return np.nan

conv['time_sec'] = conv['timestamp'].astype(str).apply(time_to_seconds)

#Z = conv['time_sec']
#print(type(Z))
#print(Z.shape)
#print(Z[0])

# Sort by student and time
conv = conv.sort_values(['student_id', 'time_sec']).reset_index(drop=True)
#print(conv.head()) #It outputs the first 5 lines of a data frame.

# ---------------------------
# HELPER FUNCTIONS
# ---------------------------

def classify_prompt(text):
    text = str(text).lower()
    if any(k in text for k in ['write', 'generate', 'draft', 'compose']):
        return 'generation'
    elif any(k in text for k in ['explain', 'why', 'what does', 'help me understand', 'clarify']):
        return 'understanding'
    elif any(k in text for k in ['improve', 'rewrite', 'revise', 'make this better', 'polish']):
        return 'refinement'
    else:
        return 'other'

def word_count(text):
    return len(str(text).split())

def type_token_ratio(text):
    words = str(text).split()
    if len(words) == 0:
        return 0
    return len(set(words)) / len(words)

def normalize(col):
    if col.max() == col.min():
        return pd.Series([0.0] * len(col), index=col.index)
    return (col - col.min()) / (col.max() - col.min())

def mean_adjacent_prompt_similarity(texts):
    texts = [str(t) for t in texts if str(t).strip() != ""]
    #It removes empty strings and ensures everything is treated as text.
    if len(texts) < 2:
        return 0.0, 0.0
    
    sims = []
    # It returns two numbers: Mean & Standard Deviation. 
    for i in range(len(texts) - 1):
        #It loops through the list and looks at texts pairwise.
        pair = [texts[i], texts[i + 1]]
        #It converts each pair into a mathematical representation based on word frequency((TF-IDF)).
        vect = TfidfVectorizer()
        tfidf = vect.fit_transform(pair)
        #It calculates a score between 0 and 1 for that pair (Cosine Similarity).
        sim = cosine_similarity(tfidf[0], tfidf[1])[0][0]
        sims.append(sim)

    return float(np.mean(sims)), float(np.std(sims))

# ---------------------------
# PROMPT TYPE
# ---------------------------

conv['prompt_type'] = conv['student_request'].apply(classify_prompt)

'''
#'.apply' Pandas method takes every individual cell in the column 'student_request', 
#one by one, and runs it through the function 'classify_prompt'.
'''
#Z = conv['prompt_type']
#print(type(Z))
#print(Z.shape)
#print(Z[259])
#print(Z)

# ---------------------------
# BASIC STUDENT-LEVEL FEATURES
# ---------------------------
grouped = conv.groupby('student_id')

#Z = grouped
#print(type(Z))
#print(len(Z))
#print(Z.nth(6))
#print(Z)

features = pd.DataFrame({'student_id': sorted(conv['student_id'].unique())})

'''
#'sorted(conv['student_id'].unique())' takes the list of unique 'student_id' and 
#puts them in ascending order. 
'''

features['num_turns'] = grouped.size().reindex(features['student_id']).values
#print(type(features['num_turns']))
#print(len(features['num_turns']))
#print(features['num_turns'].shape)
#print(features['num_turns'])

#'grouped.size()' counts how many rows(messages) exist for every 'student_id' in the object 'grouped'.
#Y = grouped.size()
#print(type(Y))
#print(Y.shape)

#X = grouped.size().reindex(features['student_id'])
#print(type(X))
#print(X.shape)

'''
#'.values' strips away the 'student_id' labels and returns only the raw numbers as a NumPy array.
'''

#W = grouped.size().reindex(features['student_id']).values
#print(type(W))
#print(W.shape)
#print(W)

features['duration_sec'] = (
                            grouped['time_sec'].max() - grouped['time_sec'].min()
                            ).reindex(features['student_id']).values
#print(type(features['duration_sec']))
#print(features['duration_sec'].iloc[29])
#print(features['duration_sec'])

#U = grouped['time_sec'].max() - grouped['time_sec'].min()
#print(type(U))
#print(U.shape)
#print(U)
#print(U.iloc[29])


#T = (grouped['time_sec'].max() - grouped['time_sec'].min()).reindex(features['student_id'])
#print(type(T))
#print(T.shape)
#print(T)
#print(T.iloc[29])

#S = T.values
#print(type(S))
#print(S.shape)
#print(S)
#print(S[29])

features['avg_prompt_chars'] = grouped['student_request'].apply(
                                                                lambda x: x.astype(str).str.len().mean()
                                                                ).reindex(features['student_id']).values

'''           

#'features['avg_prompt_chars']' returns the average length of each student's message.

#R = grouped['student_request'].apply(lambda x: x.astype(str).str.len().mean())
#'lambda x:' is for creating a one-line function without giving it a formal name.
#'x' represents all the requests for one specific student at a time, e.g.
#if we have 50 students, Pandas runs this lambda function, x, 50 times, once for each "bundle" of messages.
#The action '(x.astype(str))'  forces every item in that collection to become a text string.
''
#print(type(R))
#print(R.shape)
#print(R)
#print(R.iloc[259])

# '.str' tells Pandas totTreat every row in a column as a string so text-specific tools can be used  on them.
#'.len()' calculates the number of characters (including spaces and punctuation) in each individual row.
#'.mean()' takes all those individual lengths and calculates their mathematical average. 
'''
                                                                
#Q = R.reindex(features['student_id']).values
#print(type(Q))
#print(Q.shape)
#print(Q)
#print(Q[29])

prompt_counts = conv.groupby(['student_id', 'prompt_type']).size().unstack(fill_value=0)
#P = prompt_counts
#print(type(P))
#print(P.shape)
#print(P.iloc[29])

'''
#'prompt_counts' creates a summary table that shows the frequency of every 'prompt_type' for every student.


#'conv.groupby(['student_id', 'prompt_type'])' groups by a combination of two columns.
#It creates a unique "bucket" for every student-prompt pair e.g.,
 "Student 1 + Question", "Student 1 + Greeting".
#'.size()' counts the number of rows in each of those unique "buckets". 
#'.unstack()' takes the inner-most level of your Index, ,created by th groupby, 
#and turns it into columns.
#'fill_value=0' tells Pandas put a '0' if a student has no entries for a specific category.
'''

#N = conv.groupby(['student_id', 'prompt_type'])
#print(type(N)
#print(N.size)
#print(len(N))
#print(N.nth(9))

features = features.merge(prompt_counts, on='student_id', how='left')
'''
#'.merge()' is the command used to join two DataFrames together.
#It combines the main dataframe, features, with the 'prompt_counts' using the
#'student_id' as a common link.
'''
#print(type(features))
#print(features.shape)
#print(features.iloc[29])

for col in ['generation', 'understanding', 'refinement', 'other']:
    if col not in features.columns:
        features[col] = 0

#'normalization' of numerical results
features['generation_ratio'] = features['generation'] / features['num_turns']
#print(type(features['generation_ratio']))
#print(features['generation_ratio'].shape)
#print(features['generation_ratio'][25])
features['understanding_ratio'] = features['understanding'] / features['num_turns']
features['refinement_ratio'] = features['refinement'] / features['num_turns']

# ---------------------------
# TIME STRUCTURE FEATURES
# ---------------------------

time_features = []
#print(type(time_features))
#print(len(time_features))

'''
for sid, df_s in conv.groupby('student_id'):
    df_s = df_s.sort_values('time_sec').reset_index(drop=True)
    n = len(df_s)

    if n == 1:
        early = df_s
        late = df_s
    else:
        split_idx = max(1, n // 2)
        early = df_s.iloc[:split_idx]
        late = df_s.iloc[split_idx:]

#'df_s.sort_values('time_sec').reset_index(drop=True)' puts that student's actions
#in chronological order using the 'time_sec' column.


#If a student has a "Single Action"(n == 1) then 'arly' and 'late' are identical
#and both point to that single row.

#If there are more than one action (2 or more rows; n>1);
#'split_idx = max(1, n // 2)' finds the halfway point.
#'early = df_s.iloc[:split_idx]' takes all rows before the halfway point.
#'late = df_s.iloc[split_idx:]' takes all rows from the halfway point to the end.

#This is a classic way to create features for a ML model or data analysis.
#By dividing data, some tasks can be accomplished as follows:
#1.Did the student get 'faster' at replying in the late half?
#2.Did they use 'different keywords' in the early half versus the late half?
'''

for sid, df_s in conv.groupby('student_id'):
    df_s = df_s.sort_values('time_sec').reset_index(drop=True)
    n = len(df_s)

    if n == 1:
        early = df_s
        late = df_s
    else:
        split_idx = max(1, n // 2)
        early = df_s.iloc[:split_idx]
        late = df_s.iloc[split_idx:]

    def ratio_of_type(df_part, ptype):
        if len(df_part) == 0:
            return 0.0
        return (df_part['prompt_type'] == ptype).mean()

    time_features.append({
        'student_id': sid,
        'early_generation_ratio': ratio_of_type(early, 'generation'),
        'late_generation_ratio': ratio_of_type(late, 'generation'),
        'early_understanding_ratio': ratio_of_type(early, 'understanding'),
        'late_understanding_ratio': ratio_of_type(late, 'understanding'),
        'early_refinement_ratio': ratio_of_type(early, 'refinement'),
        'late_refinement_ratio': ratio_of_type(late, 'refinement'),
    })

time_features = pd.DataFrame(time_features)
#print(type(time_features))
#print(time_features.shape)

features = features.merge(time_features, on='student_id', how='left')

features['generation_shift'] = features['late_generation_ratio'] - features['early_generation_ratio']
'''
#'features['generation_shift']' measures how much a student's behavior changed
#between the first half (early) and second half (late) of their session regarding
#the time feature"generation".
'''
features['understanding_shift'] = features['late_understanding_ratio'] - features['early_understanding_ratio']
features['refinement_shift'] = features['late_refinement_ratio'] - features['early_refinement_ratio']

# ---------------------------
# PROMPT EVOLUTION / CONSISTENCY
# ---------------------------

evolution_features = []
#print(type(evolution_features))
#print(len(evolution_features))

for sid, df_s in conv.groupby('student_id'):
    mean_sim, std_sim = mean_adjacent_prompt_similarity(df_s['student_request'].tolist())
    evolution_features.append({
        'student_id': sid,
        'prompt_similarity_mean': mean_sim,
        'prompt_similarity_std': std_sim
    })


'''
mean_sim, std_sim = mean_adjacent_prompt_similarity(df_s['student_request'].tolist())

#This line calls a user-defined function to measure how similar a student's prompts
#are over the course of a session. In other words:
#"How often does this student revise their ideas compared to starting from scratch each time?"

#'mean_sim' (Average Similarity):
#High value (near 1.0): The student is repeating themselves or making very tiny tweaks to the same prompt.
#Low value (near 0.0): The student is jumping between completely different topics or drastically changing their requests.

#std_sim (Standard Deviation of Similarity):
#This measures consistency.

#1. Low std_sim (High Consistency)
#The student has a steady rhythm. Every prompt they write is roughly the same "distance" from the previous one.
#1.1.(High Mean + Low Std): The "Polisher." They consistently make tiny, surgical tweaks (e.g., fixing a typo, then changing one word, then adding one comma).
#1.2.(Low Mean + Low Std): The "Jumper." They consistently start completely fresh prompts that have nothing to do with the previous one.


#2. High std_sim (Low Consistency)
#The student is unpredictable. Their workflow is a mix of small tweaks and massive pivots.
#2.1.The "Trial and Error" Workflow: They might spend three turns making tiny adjustments (high similarity), and then suddenly delete everything and try a brand-new approach (low similarity).
#2.2.The "Aha!" Moment: They were stuck on one idea for a while, finally got a result they liked, and then moved on to a completely different part of the assignment.

'''

evolution_features = pd.DataFrame(evolution_features)
features = features.merge(evolution_features, on='student_id', how='left')

# ---------------------------
# ESSAY FEATURES
# ---------------------------

ess['essay_word_count'] = ess['essay'].apply(word_count)
ess['essay_ttr'] = ess['essay'].apply(type_token_ratio)
'''
#The Type-Token Ratio (TTR) is a standard linguistic measure:
#Tokens: The total number of words in a text.
#Types: The number of unique words used.
#The Formula: (unique words/ total words).
#1.High TTR (closer to 1.0): The student uses a wide variety of words.
# This usually indicates a more sophisticated or diverse vocabulary.
#2.Low TTR (closer to 0): The student repeats the same words frequently.
# This can happen in very simple writing or when a student is hyper-focused on a single repetitive topic.

'''


# compliance with the restrictions
ess['within_range'] = ess['essay_word_count'].between(300, 350).astype(int)
'''
#'.between(300, 350)'  is a filter that returns 'True' if the word count is between
#300 and 350 (inclusive), and 'False' otherwise (i.e., shorter than 300 or longer than 350).
#'ess['essay_word_count'].between(300, 350).astype(int)' creates a binary flag 
#(0 or 1) that identifies whether an essay falls within a specific target length.
'''
#print(type(ess['within_range']))
#print(len(ess['within_range']))
#print(ess['within_range'].shape)

ess['distance_from_target_words'] = (ess['essay_word_count'] - 325).abs()

features = features.merge(
                          ess[['student_id', 'essay', 'essay_word_count', 'essay_ttr', 'within_range', 'distance_from_target_words']],
                          on='student_id',
                          how='left'
                          )
                        
# ---------------------------
# SIMILARITY BETWEEN ESSAY & LLM
# ---------------------------

def similarity_to_llm(student_id):
    student_conv = conv[conv['student_id'] == student_id]
    llm_text = " ".join(student_conv['llm_response'].astype(str).tolist())

    essay_row = ess[ess['student_id'] == student_id]
    if essay_row.empty:
        return 0.0

    essay = essay_row['essay'].values[0]

    try:
        vect = TfidfVectorizer()
        tfidf = vect.fit_transform([llm_text, essay])
        return cosine_similarity(tfidf[0], tfidf[1])[0][0]
    except:
        return 0.0

'''
student_conv = conv[conv['student_id'] == student_id]
llm_text = " ".join(student_conv['llm_response'].astype(str).tolist())

#'student_conv['llm_response']' takes the column containing the AI's replies.
#'.astype(str)' ensures every reply is treated as text (this prevents errors if
 a response is missing or contains only numbers).
#'.tolist()' converts that column into a simple Python list of sentences/paragraphs.
#{" ".join(...)} concatenates all these individual responses together into one 
 giant "wall of text," separated by spaces. 

This task is the first step before performing Natural Language Processing (NLP).
 By combining all the AI's responses into 'llm_text'', the model can now calculate
 things like: 
     1. Total word count the AI sent to this student.
     2. Keyword frequency (what topics did the AI keep mentioning?).
     3. Sentiment analysis (was the AI being encouraging or critical across the whole session?).


essay_row = ess[ess['student_id'] == student_id]

#'ess['student_id'] == student_id' creates a "mask" (a list of True/False values).
 and checks every row in the 'student_id' column to see if it matches the ID you
 are currently looking for.
#'ess[...]' applies that mask to the table, pulling out only the row(s) where the match was True.

vect = TfidfVectorizer()

#TF-IDF = Term Frequency - Inverse Document Frequency.

#'vect' looks at the words in your texts (the llm_text or the essay) and assigns a
 "score" to each word based on two rules:
     #1. Term Frequency (TF): If a word appears many times in an essay, it’s probably important.
     #2. Inverse Document Frequency (IDF): If a word appears in every essay (like "the",
         "is", or "a"), it’s not very unique, so its score is lowered.

# Executing 'vect = TfidfVectorizer()' will create a "counter" that will determine
  which words in the text are the most important ones.

tfidf = vect.fit_transform([llm_text, essay])
#.fit_transform() performs the math to turn the text into a matrix of numbers (vectors)
 for the similarity check.

cosine_similarity(tfidf[0], tfidf[1])[0][0]

#'cosine_similarity(,)' gives the exact numerical overlap between these two specific
 texts, stripped of all the extra table formatting."
     1. Close to 1.0: The texts are nearly identical in their word choice and importance.
     2. Close to 0.0: The texts share almost no meaningful vocabulary.

#Why are we using this in this project?
#In short, it serves as a proxy indicator of AI dependency where;
    1. A very high score suggests the student might have copied and pasted parts
       of the AI's output directly into their essay.
    2. A low score suggests they used the AI for ideas but wrote the essay in their own words.

'''

features['llm_similarity'] = features['student_id'].apply(similarity_to_llm)
#Instead of writing a long and slow loop, Pandas' default method for quickly 
#transforming data is '.apply()'. It automatically performs the search for each
#student, based on 'student_id'.
#print(type(features['llm_similarity']))
#print(len(features['llm_similarity']))

# =========================================================
# ESSAY-LLM EMBEDDING SIMILARITY
# =========================================================
# Sentence-BERT embedding similarity:
# measures semantic similarity in meaning, not just wording
# high value -> essay stays close in meaning to LLM responses

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

'''
#"all-MiniLM-L6-v2" is a lightweight transformer model that:
    1. Converts sentences into numerical vectors (embeddings)
    2. Captures meaning (semantics) and not just words.
#Therefore, the higher the value of "embedding_similarity", the closer the essay 
 remains in terms of meaning to the LLM responses.
'''
def embedding_similarity(student_id):
    student_conv = conv[conv['student_id'] == student_id]
    llm_text = " ".join(student_conv['llm_response'].astype(str))
    essay = ess[ess['student_id'] == student_id]['essay'].values[0]

    try:
        embeddings = embedding_model.encode([llm_text, essay])
        return cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    except:
        return 0.0

features['embedding_similarity'] = features['student_id'].apply(embedding_similarity)

# ---------------------------
# COMPOSITE INDICATORS
# ---------------------------

features['engagement_score'] = (normalize(features['num_turns']) +
                                normalize(features['duration_sec']) +
                                normalize(features['avg_prompt_chars']))
                                
''' It should be mentioned that with regard to users’ skills in dealing with LLM 
    and especially with the APIs, we can consider the following categorization;
        • Beginners who are more likely to be in a state of confusion.
        • Intermediates who are more likely to be in a state of exploration.
        • Advanced users who already know how to use AI efficiently.
    Despite this awareness and due to a lack of knowledge about the group of students
    in this study, I would like to rank the students according to their work effort.
    I will consider their effort, speed, and perseverance, make them all comparable,
    and add them up to identify the "high performers".
'''

features['cognitive_score'] = (normalize(features['understanding_ratio']) +
                               normalize(features['refinement_ratio']) +
                               normalize((-1)*features['prompt_similarity_mean']))  
                               
'''
#'understanding_ratio' (+): How often the student asks clarifying questions or confirms concepts.
  The higher, the better.
#'refinement_ratio' (+): It measures how often the student improves or builds upon their previous ideas.
  The higher, the better.
#'features['prompt_similarity_mean']' (-): It flips the similarity score; 
      1. High similarity (copying & pasting the same prompt) results in a low (negative) value.
      2. Low Similarity (changing ideas and evolving the conversation) becomes a high (positive) value.
  So, 'prompt_similarity_mean'(repetition) is treated as a penalty.
'''

features['dependency_score'] = (normalize(features['generation_ratio']) +
                                normalize(features['llm_similarity']))
                                

'''
#'features['dependency_score']' is the measure of depedency. 

#It combines two specific "red flag" behaviors into one metric:
    1. 'generation_ratio': The extent of the overall interaction between the generation
       of new AI content and the creation of original content by students.
    2. 'llm_similarity': The extent of the overall similarity between the student's
       final essay and the text generated by the AI (the "copy-paste" factor).
    So, the lower the better.
'''

features['task_alignment_score'] = (normalize(features['within_range']) +
                                    normalize((-1)*features['distance_from_target_words']))
                                    
'''
#The purpose of this command is to measure how well a student has followed the specific task rules.
 So, the higher the better.
#It is worth mentioning that it penalizes students based on how far they were from the goal.
'''

features['essay_outcome_score'] = (normalize(features['essay_ttr']) +
                                   normalize((-1)*features['distance_from_target_words']))

'''
#It attempts to find a trade-off between writing quality (vocabulary) and adherence
 to instructions (word count) as; 
     1.'essay_ttr (+)': Indication of vocabulary diversity (Reward). 
     2.'distance_from_target_words' (-): Indocation pf the Precision (Penalty).
'''

features['collaboration_index'] = (features['engagement_score'] +
                                   features['cognitive_score'] +
                                   features['task_alignment_score'] +
                                   features['essay_outcome_score'] +
                                   (-1)*features['dependency_score'])

# =========================================================
# CLUSTERING (KMEANS)
# =========================================================
# Clustering groups students into similar interaction patterns.
# It does not predict anything; instead, it discovers groups of
# students whose indicators look similar.
#
# Here, KMeans uses several indicators together and assigns each
# student to one cluster. This helps reveal broader interaction
# styles, such as more dependent, more revision-oriented, or
# more repetitive users.
cluster_features = features[[
    'generation_ratio',
    'understanding_ratio',
    'refinement_ratio',
    'llm_similarity',
    'embedding_similarity',
    'prompt_similarity_mean',
    'within_range'
]].copy()

# Standardize features before clustering
scaler = SC()
X_scaled = scaler.fit_transform(cluster_features)

# KMeans:
# splits students into 3 groups based on similarity in indicators
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
features['cluster'] = kmeans.fit_predict(X_scaled)


# ---------------------------
# SIMPLE PROFILE LABELS
# ---------------------------

def classify_profile(row):
    if row['generation_ratio'] > 0.4 and row['llm_similarity'] > 0.7:
        return 'High Generator Reliance'
    elif row['refinement_ratio'] + row['understanding_ratio'] > 0.5 and row['prompt_similarity_mean'] < 0.5:
        return 'Iterative Collaborator'
    elif row['within_range'] == 1 and row['generation_ratio'] < 0.2 and row['llm_similarity'] < 0.7:
        return 'Task-aligned Autonomous User'
    elif row['essay_word_count'] > 500 or row['essay_word_count'] < 250:
        return 'Task-misaligned User'
    else:
        return 'Mixed Pattern'

'''
1. The term 'High Generator Reliance' suggests that the user accepts the AI output with
   minimal changes, either due to a lack of creativity or because they have overlooked 
   'hallucinations' (factual inaccuracies) in the text."
2. In frameworks for human-AI interaction, an "iterative collaborator" is considered
   a "power user" who treats AI as a creative partner and not as a simple search engine.
3. 'Task-aligned Autonomous User' represents a 'High-Agency' user who follows task constraints 
    while maintaining original human-centric content (Low AI-reliance).
'''

features['profile'] = features.apply(classify_profile, axis=1)
#print(type(features['profile']))
#print(len(features['profile']))
#print(features['profile'][0])

# ---------------------------
# SAVE OUTPUTS
# ---------------------------

#features.to_csv(r'C:\Users\YourName\Documents\PhD_Project\features.csv', index=False)
#[r'C:\Users\YourName\Documents\PhD_Project\features.csv] is a guide that shows
#how to specify an address on the local device for saving results.

# ---------------------------
# PLOTS
# ---------------------------

# 1. generation requests vs TF-IDF essay-LLM similarity

plt.figure(figsize=(6, 4))
plt.scatter(features['generation_ratio'], features['llm_similarity'])
plt.xlabel('Generation Ratio')
plt.ylabel('LLM Similarity')
plt.title('Generation Requests vs Essay–LLM Similarity')
plt.tight_layout()
plt.savefig('alma_generation_vs_similarity_revised.png')
plt.show()

'''
1. X-Axis (Generation Ratio): Represents the quantity of AI-generated content. 
   The higher the level, the worse it is.
2. Y-Axis (LLM Similarity): The higher the linguistic fingerprint of the text, 
   the more similar it is to that of a standard LLM.
   
   Plot Analysis;

   1. Each dot is one user/essay.
   2. If the dots are grouped in the upper right corner, this indicates a group 
      of users with 'High Dependency'. If they are grouped in the lower left 
      corner, this indicates users with 'Low Dependency'.
'''
# 2. engagement vs essay word count

plt.figure(figsize=(6, 4))
plt.scatter(features['num_turns'], features['essay_word_count'])
plt.xlabel('Number of Turns')
plt.ylabel('Essay Word Count')
plt.title('Engagement vs Essay Word Count')
plt.tight_layout()
plt.savefig('alma_turns_vs_wordcount_revised.png')
plt.show()


#correlation = features['num_turns'].corr(features['essay_word_count'])
#print(f"Correlation (r): {correlation:.4f}")

'''
   Plot Analysis;

1. Points scattered all over the map mean that there is no "rule".
2. Almost Vertical Columns: 
    2.1) Almost everyone wrote approximately 300 words, regardless of the number of turns.
    2.2) Points on the far left side: lots of writing, almost no chat (less than 3)
    2.3) Most of users (on the left side) are sticking to a set number of turns 
        (e.g., 3 to 7) regardless of how much they write (between 300 and 400 words).
    2.4) The point on the very top-left: Task-misaligned User
    2.5) The points at the very bottom: lots of chat, but very small writing.
    vertical lines, it means 
3. Outliers:
        3.1) Points on the far left side: lots of writing, almost no chat (less than 3)
        3.2) The points at the very bottom: lots of chat, but very small writing.  
 

    "The correlation coefficient (r = 0.0707) indicates no significant linear relationship
    between interaction volume ('num_turns') and output length ('essay_word_count').   
    Consequently, these variables appear statistically independent."

'''

# 3. prompt repetition vs collaboration quality

plt.figure(figsize=(6, 4))
plt.scatter(features['prompt_similarity_mean'], features['collaboration_index'])
plt.xlabel('Mean Adjacent Prompt Similarity')
plt.ylabel('Collaboration Index')
plt.title('Prompt Repetition vs Collaboration Index')
plt.tight_layout()
plt.savefig('alma_prompt_similarity_vs_index.png')
plt.show()

#correlation = features['prompt_similarity_mean'].corr(features['collaboration_index'])
#print(f"Correlation (r): {correlation:.4f}")

'''
1. X-axis values suggest iterative stagnation or repetitive refinement.
2. Y-axis represents the Measure of partnership, the higher the better.

   Plot Analysis;

    1. The “Creative” Zone, low similarity and medium to high collaboration (left): 
            These users develop diverse ideas and create something unique with the help of AI.
    2. The “Frustration-” or “Fine-Tuning-” Zone, high similarity (top right): 
        2.1) If collaboration is also high here, the user is likely working repeatedly
             on the further development of a single idea. 
        2.2) If collaboration is low, they could end up in an 'endless loop' or
             'fail' to achieve what they expect from the AI.
    3. The "Direct Command" zone, very low similarity (far left): The user enters
       one or two completely different commands and is finished quickly.


    "The correlation coefficient (r = 0.0733) indicates no significant linear relationship
    between ('prompt_similarity_mean') and ('collaboration_index').   

'''



# 4. compare word-level and semantic similarity

plt.figure(figsize=(6, 4))
plt.scatter(features['llm_similarity'], features['embedding_similarity'])
plt.xlabel('TF-IDF Similarity')
plt.ylabel('Embedding Similarity')
plt.title('Word-Level vs Semantic Similarity')
plt.tight_layout()
plt.savefig('alma_tfidf_vs_embedding_similarity.png')
plt.show()

"""
X-axis (TF-IDF Similarity) measures word-level overlap
        → “Does the student use the same words/expressions as in the LLM?”

Y-axis (Embedding Similarity) measures whether the essay and the LLM text convey
        the same meaning, regardless of their wording.
        → “Do they mean the same thing, even with different words?”


   Plot Analysis;
    
    1. Top-right (high TF-IDF, high embedding): same words AND same meaning
    
        "This suggests a likely strong reliance (copy-paste)."
        
    2. Top-left (low TF-IDF, high embedding): different words , same meaning

        "This suggests a plausible ideal learning behavior."

    3. Bottom-right (high TF-IDF, low embedding): same words but meaning drift
      (rare but interesting)

        "This suggests a plausible partial plagiarism or misunderstanding."

    4. Bottom-left (low TF-IDF, low embedding): different words AND different meaning
       (LLM didn’t influence much.)

        "This suggests an independent work or off-topic writing."
"""

# 5. cluster view using generation ratio and semantic similarity

plt.figure(figsize=(6, 4))
plt.scatter(
    features['generation_ratio'],
    features['embedding_similarity'],
    c=features['cluster']
)
plt.xlabel('Generation Ratio')
plt.ylabel('Embedding Similarity')
plt.title('KMeans Clusters of Student-LLM Interaction')
plt.tight_layout()
plt.savefig('alma_clusters_generation_embedding.png')
plt.show()

"""
X-axis (Generation Ratio): “How much of the content comes from the LLM?”
    Higher → more LLM-generated / dependent
    
Y-axis (Embedding Similarity): “How semantically similar is the essay to the LLM output?”
    Higher → stronger conceptual alignment


    "Each color = a KMeans cluster" → Students with the same point color behave similarly.

   Plot Analysis;
       
   1.Top-right (high generation, high similarity): heavy LLM use & strong semantic match
     (LLM-driven writing)

        "This suggests a Likely copying or close paraphrasing."

    2. Top-left (low generation, high similarity): Low reliance but still semantically
        aligned (good learning)
        
        "This suggests that the student understood and reproduced the ideas 
         independently."

    3. Bottom-right (high generation, low similarity): high reliance but final
       text diverges (inefficient or confused use)

        "This may indicate editing without understanding."

    4. Bottom-left (low generation, low similarity): Low LLM use & low similarity

        "This could indicate independence or off-track work."

    Conclusion;
    
    This clustering can uncover interaction archetypes, including

        → “Heavy dependers”
        → “Independent learners”
        → “Semantic adopters”
        → “Misaligned users”
        
    In other words, this plot facilitates the transition from key performance 
    indicators to behavioral profiles.

"""
# 6. clusters compared against repetition and collaboration quality

plt.figure(figsize=(6, 4))
for cl in sorted(features['cluster'].unique()):
    subset = features[features['cluster'] == cl]
    plt.scatter(
        subset['prompt_similarity_mean'],
        subset['collaboration_index'],
        label=f'Cluster {cl}'
    )
plt.xlabel('Mean Adjacent Prompt Similarity')
plt.ylabel('Collaboration Index')
plt.title('Clusters, Repetition, and Collaboration Quality')
plt.legend()
plt.tight_layout()
plt.savefig('alma_clusters_prompt_similarity_index.png')
plt.show()

""" 

    "This study investigates whether student prompts influence the quality of 
     collaboration."

X-axis (Mean Adjacent Prompt Similarity): examines the similarity of consecutive
       prompts.
       
       Interpretation:
           High → repetitive / stuck / rephrasing same thing
           Low → exploratory / evolving prompts
           
Y-axis (Collaboration Index): overall quality of collaboration (the composite metric)
       Interpretation:
           Higher → more effective, meaningful interaction

   Plot Analysis;

   1. Left side (low prompt similarity):The prompts change over time. In other words,
      the student explores, refines, and reflects.

        "This often indicates a higher quality of collaboration."

    2. Right side (high prompt similarity): The prompts are very similar. In other
       words, the student keeps going in circles during the learning process, get
       stuck, or repeatedly encounter the same learning model.

        "This often indicates a lower quality of collaboration."
     
”"""

print("Done. Features and plots saved.")