#!/usr/bin/env python
# coding: utf-8

# In[26]:


# Loading DataSet
import pandas as pd
from sklearn.linear_model import LogisticRegression
import sklearn
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from matplotlib.pyplot import pie, axis, show
import seaborn as sns
sns.set()
get_ipython().run_line_magic('matplotlib', 'inline')
import warnings
warnings.filterwarnings('ignore')


# In[3]:


# load dataset
dia = pd.read_csv("F:\Analytics\Pratice data\diabetes.csv")
dia.head(3)


# ### Insights

# In[4]:


dia.describe()


# ### Feature selection 

# In[6]:


import seaborn as sns
sns.set()
sns.heatmap(dia.corr(),annot=True)


# ### Data Modelling

# In[9]:


# split dataset in features and target variable
X=dia.iloc[:,:-1] # Excluding last one column features
y=dia.Outcome ##Target variable


# In[ ]:


# split dataset in training and testing data set 
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=0)


# Here, the Dataset is broken into two parts in a ratio of 75:25. It means 75% data will be used for model training and 25% for model testing

# ###  Model Development and Prediction

# In[11]:


#instantiate moodel using default parameters
logreg=LogisticRegression()

#fit the model with data
logreg.fit(X_train,y_train)


# In[12]:


y_pred=logreg.predict(X_test)


# ### Evaluate the Model

# Confusion Matrix: Shows the number of correct and incorrect predictions broken down by each class.

# Classification Report: Provides precision, recall, f1-score, and support, offering a comprehensive view of model performance.

# In[22]:


from sklearn.metrics import accuracy_score, precision_score,recall_score, classification_report, confusion_matrix

# Accuracy
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("Classification Report:")
print(classification_report(y_test, y_pred))


# In[23]:


import numpy as np
print("Test Accuracy:",accuracy_score(y_test, y_pred))
print("Train accuracy:", np.round(accuracy_score(y_train,logreg.predict(X_train))))                                                             
print("F1 Score:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test, y_pred))
print("Recall:",recall_score(y_test, y_pred))
## Train>Test (Overfit)


# 1. We got a classification rate of 0.79 or 79% which is a good accuracy
# 2. Precision is about being precise. how accurate your model is. In other words, when the model makes a prediction how often it is correct.
#    In this, when the logistic model predicted patients are going to suffer from diabetes, that patients have 73% of the time.
# 3. Recall - If there are patients who have diabetes in the test set and your logistic regression model can identify it 57% of the time.
# 4.  Precision measures the proportion of true positives among all the positive predictions, while recall measures the proportion of true positives among all the actual positives. F1-score is the harmonic mean of precision and recall.
# 5. Precision : Measures the accuracy of positive predictions.
# 6. Recall : Indicates how many actual positives were correctly identified.
# 7. F1-Score : Balances precision and recall into a single score.

# ### ROC curve

# 1. Receiver Operating Characteristic (ROC) curve is a plot of the true positive rate against the false positive rate.
# 2. Reciever operating characteristic curve plots the true positive (TP) rate versus the false positive (FP) rate at different classification thresholds. The thresholds are different probability cutoffs that separate the two classes in binary classification. It uses probability to tell us how well a model separates the classes.
# 3. Area under Cureve (AUC) score of around .5 would mean that the model is unable to make a distinction between the two classes and the curve would look like a line with a slope of 1. An AUC score closer to 1 means that the model has the ability to separate the two classes and the curve would come closer to the top left corner of the graph.

# In[27]:


y_pred_proba = logreg.predict_proba(X_test)[::,1]
fpr, tpr, _ = metrics.roc_curve(y_test,  y_pred_proba)
auc = metrics.roc_auc_score(y_test, y_pred_proba)
plt.plot(fpr,tpr,label="data 1, auc="+str(auc))
plt.legend(loc=4)
plt.show()


# AUC score for the case is 0.88. AUC score 1 represents a perfect classifier, and 0.5 represents a worthless classifier.

# In[ ]:




