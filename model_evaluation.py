from sklearn.model_selection import learning_curve,validation_curve,ShuffleSplit
from sklearn.tree import DecisionTreeRegressor
import numpy as np
import matplotlib.pyplot as plt

def ModelLearning(X,y):
  #CV Setup
  cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)

  #get different training sizes
  train_sizes = np.rint(np.linspace(1, X.shape[0]* 0.8 - 1, 9)).astype(int)

  fig = plt.figure(figsize=(10,10))
  for k, depth in enumerate([1,3,6,10]):
    tree_regressor = DecisionTreeRegressor(max_depth=depth)

    #learning curve computation
    sizes, train_scores, test_scores = learning_curve(tree_regressor, X, y, cv=cv, train_sizes=train_sizes, scoring='r2')

    #mean and std
    training_mean = np.mean(train_scores,axis=1)
    training_std = np.std(train_scores,axis=1)
    testing_mean = np.mean(test_scores,axis=1)
    testing_std = np.std(test_scores,axis=1)

    ax = fig.add_subplot(2,2,k+1)
    ax.plot(sizes, training_mean, 'o-', color='r',label='Training Score')
    ax.set_xlabel("Training Size")
    ax.set_ylabel("R2 Score")
    ax.plot(sizes, testing_mean, 'o-', color='g',label='Testing Score')
    ax.set_xlabel("Training Size")
    ax.set_ylabel("R2 Score")
    ax.fill_between(sizes, training_mean - training_std, training_mean + training_std, alpha=0.15, color='r')
    ax.fill_between(sizes, testing_mean - testing_std, testing_mean + testing_std, alpha=0.15, color='g')
  fig.suptitle('Decision Tree Regressor Learning Curve')
  handles, labels = ax.get_legend_handles_labels()
  fig.legend(handles, labels, bbox_to_anchor=(1.05,1), loc="lower left", fontsize=10)
  plt.tight_layout()
  plt.show()


#validation curve
def ModelComplexity(X,y):
  #CV set-up
  cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)
  #max_depths
  max_depth = np.arange(1,11)
  #model
  tree_regressor = DecisionTreeRegressor()

  #validation curve
  train_scores, test_scores = validation_curve(tree_regressor, X, y, param_name='max_depth', param_range=max_depth, cv=cv, scoring='r2')

  #mean and std
  training_mean = np.mean(train_scores,axis=1)
  training_std = np.std(train_scores,axis=1)
  testing_mean = np.mean(test_scores,axis=1)
  testing_std = np.std(test_scores,axis=1)

  #plot
  plt.figure(figsize=(6,4))
  plt.plot(max_depth, training_mean, 'o-', color='r', label='Training Score')
  plt.plot(max_depth, testing_mean, 'o-', color='g', label='Testing Score')
  plt.fill_between(max_depth, training_mean - training_std, training_mean + training_std, alpha=0.15, color='r')
  plt.fill_between(max_depth, testing_mean - testing_std, testing_mean + testing_std, alpha=0.15, color='g')
  plt.legend(bbox_to_anchor=(1.05,1), loc='lower left', borderaxespad=0.)
  plt.title('Validation Curve with Decision Tree Regressor')
  plt.xlabel('Max Depth')
  plt.ylabel('Score')
  plt.ylim(0.0, 1.0)
  plt.show()

