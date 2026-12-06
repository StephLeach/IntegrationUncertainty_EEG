import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import mne
from mne import io
from mne.preprocessing import ICA
from mne.time_frequency import tfr_morlet, tfr_multitaper, tfr_stockwell
from mne_faster import (find_bad_channels, find_bad_epochs, find_bad_components, find_bad_channels_in_epochs)
from autoreject import AutoReject
from autoreject import get_rejection_threshold
from autoreject import Ransac
try:
    import mne_icalabel
    from mne_icalabel import label_components
except:
    print("could not load ica label or label components")
import numpy as np
import numpy.linalg as LA
import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy.matlib as mb
import seaborn as sns
import sys
sys.path.append("/data/backed_up/shared/TRIIMS/eeg/scripts/")
import re
import glob
import pickle
import argparse
from datetime import datetime
from comp_model_functions import ModelBeliefGeneration, MPEModel, MPEModel_Dichotomous, format_subj_data_for_model_input, gen_model_plots, calc_entropy
from sklearn.linear_model import LinearRegression, Lasso, Ridge
import scipy
from scipy.special import logit
from scipy import stats
from scipy.stats import entropy #this looks right https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split, ShuffleSplit, cross_val_score, cross_val_predict, KFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, cross_val_predict
from joblib import Parallel, delayed
#from sklearn.utils.parallel import Parallel, delayed
from itertools import product
from scipy.ndimage import label
### this is necessary when using joblib to avoid parallelization issues
import warnings


def run_full_TFR_classification(x_data, y_data, classes, permutation = False):
	''' clasification analysis with LDA, inputing one frequency at a time. Time-frequency prediction (Figure 3B)
	Results then feed to RSA regression (Figure 4)
	'''

	lda = LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')

	if permutation:
		cv = KFold(n_splits=4, shuffle=True, random_state=np.random.randint(9)+1)
		n_scores = np.zeros((y_data.shape[0],len(classes)))
		permuted_order = np.arange(x_data.shape[0])
		np.random.shuffle(permuted_order)
		xp_data = x_data[permuted_order,:] # permuate trial, first dim
		scores = cross_val_predict(lda, xp_data, y_data, cv=cv, method='predict_proba', n_jobs = 1, pre_dispatch = 1)
		n_scores[:,:] = scores
	else:
		# do this 10 times then average?
		n_scores = np.zeros((y_data.shape[0],len(classes),10))
		for n in np.arange(10):
			cv = KFold(n_splits=4, shuffle=True, random_state=n*6)
			scores = cross_val_predict(lda, x_data, y_data, cv=cv, method='predict_proba', n_jobs = 1, pre_dispatch = 1)
			n_scores[:,:,n] = scores
		n_scores = np.mean(n_scores,axis=2) # average acroos random CV runs

	n_scores = logit(n_scores) #logit transform probability
	n_scores[n_scores==np.inf]=36.8 #float of .9999999999xx
	n_scores[n_scores==np.NINF]=-36.8 #float of -.9999999999xx

	return n_scores

def run_dim_prediction(tfr, permutation = False):

    tfr_data = tfr.data

    if permutation:
        num_permutations = 1000
        trial_prob = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3],2, 3, num_permutations))
    # elif not full_TFR:
    # 	trial_prob = np.zeros((tfr_data.shape[0],tfr_data.shape[3],2)) #trial by time by labels (8)
    else: #elif full_TFR:
        trial_prob = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3],2, 3)) #trial by freq by time by labels (8)

    for t in np.arange(tfr.times.shape[0]):
        #y_data = tfr.metadata.cue.values.astype('str')
        state_y = tfr.metadata.sE.values.round().astype('str')
        colors_y = tfr.metadata.cE.values.round().astype('str')
        #shapes_y = tfr.metadata.Shape.values.astype('str')
        tasks_y = tfr.metadata.tE.values.round().astype('str')
        if t == 1:
            print(tasks_y)
        y_data_list = [state_y, colors_y, tasks_y]

        if permutation:
            for y, y_data in enumerate(y_data_list):
                for f in np.arange(tfr_data.shape[2]):
                    for n_p in np.arange(num_permutations):
                        x_data = tfr_data[:,:,f,t]
                        n_scores = run_full_TFR_classification(x_data, y_data, np.unique(y_data), permutation = True)
                        trial_prob[:,f,t,:,y,n_p] = n_scores
        else:
            for y, y_data in enumerate(y_data_list):
                for f in np.arange(tfr_data.shape[2]):
                    x_data = tfr_data[:,:,f,t]
                    n_scores = run_full_TFR_classification(x_data, y_data, np.unique(y_data), permutation = False)
                    trial_prob[:,f,t,:, y] = n_scores

    #saving posterior prob into numpy array
    if permutation:
        np.save((output_path+'/time_freq/%s_prob_dim_permutation' %sub), trial_prob)
    else:
        np.save((output_path+'/time_freq/%s_tfr_dim_prob' %sub), trial_prob)

def matrix_permutation(M1, M2, threshold, p, ttest=True):
	''' randomize permutation test for element wise comparison'''
	if M1.shape[0] != M2.shape[0]:
		print("check matrix dimesnion")
		return

	#this is for independent samples
	# num_sub = M1.shape[0]
	# mats = np.vstack([M1,M2])
	# rand_vec = np.random.permutation(np.arange(mats.shape[0])) #permute on the first dimension, subject
	# pM1 = mats[rand_vec[0:num_sub],:,:]
	# pM2 = mats[rand_vec[num_sub:],:,:]
	# dM = pM1 - pM2
	
	# -- steph change... need to make subject first dimension ... okay, assuming dims are: [sub, freq, time]
	# M1_tmp = np.zeros((M1.shape[2], M1.shape[0], M1.shape[1]))
	# M1 = M1_tmp
	# M2 = np.zeros(M1.shape)
	
	# related sample permutation test
	num_sub = M1.shape[0]
	dM = M1 - M2

	#get null_districution
	null_mass = np.zeros(5000)
	for iter in np.arange(5000):
		rand_vec = (2*np.random.randint(0,2,size=(num_sub))-1)
		perumted_M = np.zeros(np.shape(dM))

		for i, r in enumerate(rand_vec):
			perumted_M[i,:,:] = dM[i,:,:] * r

		if not ttest: # permutation test of mean diff
			mat = perumted_M.mean(axis=0)
		if ttest:
			mat = stats.ttest_1samp(perumted_M,0,0)[0]

		mass = 0
		#positive
		cmat, num_clust = label(mat>threshold)
		for c in np.arange(1,np.max(num_clust)+1):
			temp_mass = np.sum(mat[cmat==c])
			if temp_mass > mass:
				mass = temp_mass

		mass = 0
		#negative
		cmat, num_clust = label(mat<-1*(threshold))
		for c in np.arange(1,np.max(num_clust)+1):
			temp_mass = np.sum(mat[cmat==c])
			if abs(temp_mass) > mass: #flip the sign
				mass = abs(temp_mass)
		null_mass[iter] = mass

	pos_mass_thresh = np.quantile(null_mass, 1-0.5*p)
	neg_mass_thresh = np.quantile(null_mass, 1-0.5*p)

	# do the cluster formation and test
	if not ttest:
		mat = dM.mean(axis=0)
	if ttest:
		mat = stats.ttest_1samp(dM,0,0)[0]

	cmat, num_clust = label(mat>threshold)
	mask = np.zeros(np.shape(mat))
	for c in np.arange(1,np.max(num_clust)+1):
		if np.sum(mat[cmat==c]) > pos_mass_thresh:
			mask = mask + np.array(cmat==c) # if greater than treshold, include ?
	#negative
	cmat, num_clust = label(mat<-1*(threshold))
	for c in np.arange(1,np.max(num_clust)+1):
		if abs(np.sum(mat[cmat==c])) > neg_mass_thresh:
			mask = mask + np.array(cmat==c)

	return mask, mat



    
#decoding_all_chans
def decoding_prediction_parallel(t, tfr_data_full, y_train, meta_df, num_permutations=1):
    results = {} # dictionary to save "trial_prob" to
    # -- pull out current time point from tfr_data
    tfr_data = np.squeeze(tfr_data_full[:,:,:,t]) # tfr dims: trial x chan x freq x time
    # NEW tfr dims: trial x chan x freq (3D)
    trial_prob = np.zeros((tfr_data.shape[2], num_permutations)) # freq x num_permutations
    trial_predict = np.zeros((tfr_data.shape[0], tfr_data.shape[2], num_permutations)) # freq x num_permutations
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0)) # LinearRegression()) # Standardize features by removing the mean and scaling to unit variance
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    # ~~ StandardScaler ~~ pipeline steps according to stackoveflow:
    #   Step 0: The data are split into TRAINING data and TEST data according to the cv parameter that you specified.
    #   Step 1: the scaler is fitted on the TRAINING data
    #   Step 2: the scaler transforms TRAINING data
    #   Step 3: the models are fitted/trained using the transformed TRAINING data
    #   Step 4: the scaler is used to transform the TEST data
    #   Step 5: the trained models predict using the transformed TEST data
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    # suggestion from JF, do logit transform first, then linear regression
    # if not(any(y>1.0)):
    #     y_train = np.log(y / (1-y)) # now apply logit transform ... normalize data so that decoder works better (can't do this for entropy becasue there is no upper bound)
    # else:
    #     y_train = y
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data.shape[2]):
        for n_p in np.arange(num_permutations):
            #                                       X (test),       Y (train)
            y_predict = cross_val_predict(pipeline, tfr_data[:,:,f], y_train, groups = groups, cv = gkf) #, cv = LeaveOneGroupOut())
            # y_predict should be a vector of len==trials
            trial_prob[f,n_p] = np.corrcoef(y_train, y_predict)[0,1] # this is correlation coefficient ... n_scores
            trial_predict[:,f,n_p] = y_predict
                
    results['time_point'] = t
    
    if num_permutations <= 1:
        trial_prob = np.squeeze(trial_prob) # now 1D vec (frequency)
        trial_predict = np.squeeze(trial_predict) # now 2D vec (trial x frequency)
    #trial_prob = np.mean(trial_prob, axis=2) # average over permutations
    
    results['trial_prob'] = trial_prob
    results['trial_predict'] = trial_predict
    
    return results


# [center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_data, tfr_data]
def searchlight_prediction_parallel(t, inputs, num_permutations=1):
    results = {} # dictionary to save "trial_prob" to
    time_range_rad = 4 # using +/- 2 in preparation for downsampling from 512 to 64 (div by 8)
    # variables inside the function
    #      0             1            2               3        4     5        6
    # [center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_df, tfr_data]
    chan_idxs = inputs[3]
    chan_idxs.append(inputs[1])
    meta_df = inputs[5]
    tfr_data_full = inputs[6] # tfr dims: [0] trial by [1] chn by [2] freq by [3] time
    #print(tfr_data_full.shape)
    #tfr_data_full = tfr_data_full[:,chan_idxs,:,:] # THIS IS DONE OUTSIDE THE FUNCITON NOW
    # -- pull out current time WINDOW from tfr_data
    tfr_data = tfr_data_full[:,:,:,max(0,t):min(tfr_data_full.shape[3],t+time_range_rad)] # shape is [trial, chans, freq, time]
    del tfr_data_full # delete so save some memory space
    #tfr_data = np.squeeze(tfr_data_full[:,:,:,t]) # tfr dims: trial x chan x freq x time
    transposed_tfr_data = np.transpose(tfr_data, (0, 2, 1, 3)) # tfr OLD dims: trial x chan x freq x time ... tfr NEW dims: trial x freq x chan x time
    tfr_data_T_reshaped = transposed_tfr_data.reshape(transposed_tfr_data.shape[0], transposed_tfr_data.shape[1], -1) # combine chans and time
    # NEW tfr dims: trial x freq x chans+time (3D)
    del tfr_data
    
    trial_prob = np.zeros((tfr_data_T_reshaped.shape[1], num_permutations)) # freq x num_permutations
    trial_predict = np.zeros((tfr_data_T_reshaped.shape[0], tfr_data_T_reshaped.shape[1], num_permutations)) # trial x freq x num_permutations
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0)) # LinearRegression()) # Standardize features by removing the mean and scaling to unit variance
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    # ~~ StandardScaler ~~ pipeline steps according to stackoveflow:
    #   Step 0: The data are split into TRAINING data and TEST data according to the cv parameter that you specified.
    #   Step 1: the scaler is fitted on the TRAINING data
    #   Step 2: the scaler transforms TRAINING data
    #   Step 3: the models are fitted/trained using the transformed TRAINING data
    #   Step 4: the scaler is used to transform the TEST data
    #   Step 5: the trained models predict using the transformed TEST data
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - 
    # suggestion from JF, do logit transform first, then linear regression
    y_train = inputs[4]
    # if not(any(y>1.0)):
    #     y_train = np.log(y / (1-y)) # now apply logit transform ... normalize data so that decoder works better (can't do this for entropy becasue there is no upper bound)
    # else:
    #     y_train = y
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data_T_reshaped.shape[1]):
        for n_p in np.arange(num_permutations):
            #                                       X (test),       Y (train)
            y_predict = cross_val_predict(pipeline, tfr_data_T_reshaped[:,f,:], y_train, groups = groups, cv = gkf) #, cv = LeaveOneGroupOut())
            # y_predict should be a vector of len==trials
            trial_prob[f,n_p] = np.corrcoef(y_train, y_predict)[0,1] # this is correlation coefficient ... n_scores
            trial_predict[:,f,n_p] = y_predict
    
    results['num_features'] = tfr_data_T_reshaped.shape[2]
    results['time_point'] = t
    
    if num_permutations <= 1:
        trial_prob = np.squeeze(trial_prob) # now 1D vec (frequency)
        trial_predict = np.squeeze(trial_predict)
    #trial_prob = np.mean(trial_prob, axis=2) # average over permutations
    
    results['trial_prob'] = trial_prob
    results['trial_predict'] = trial_predict
    del tfr_data_T_reshaped
    
    return results # save channel level output outside parallel loop after adding time back in
    
    

#decoding_all_chans
def crosstemporal_decoding_prediction_parallel(t, tfr_data_full, y, meta_df):
    # input t is the TRAIN timing point
    results = {} # dictionary to save "trial_prob" to
    # -- pull out current time point from tfr_data
    X_train_data = np.squeeze(tfr_data_full[:,:,:,t]) # tfr dims: trial x chan x freq x time
    # NEW tfr dims: trial x chan x freq (3D)
    tfr_test_data = tfr_data_full # tfr dims: trial x chan x freq x time
    
    
    trial_prob = np.zeros((tfr_data_full.shape[2], tfr_data_full.shape[3])) # freq x time
    trial_predict = np.zeros((tfr_data_full.shape[0], tfr_data_full.shape[2], tfr_data_full.shape[3])) # trial x freq x time
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0)) # LinearRegression()) # Standardize features by removing the mean and scaling to unit variance
    # suggestion from JF, do logit transform first, then linear regression
    if not(any(y>1.0)):
        y_train = np.log(y / (1-y)) # now apply logit transform ... normalize data so that decoder works better (can't do this for entropy becasue there is no upper bound)
    else:
        y_train = y
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data_full.shape[2]):
        for tt in np.arange(tfr_data_full.shape[3]):
            X_test_time = tfr_test_data[:,:,f,tt]
            y_predict = np.ones(len(y_train)) * np.nan
            for train_idx, test_idx in gkf.split(X_train_data[:,:,f], y_train, groups):
                # print("train", train_idx)
                # print("test", test_idx)
                # "c"+2
                # train_idx will be a list of all train indices
                # test_idx will be a list of all test indices
                pipeline.fit(X_train_data[train_idx,:,f], y_train[train_idx])
                y_predict[test_idx] = pipeline.predict( X_test_time[test_idx,:] ) #c_searchlight_data[test_inds,:])
                #y_predict[test_idx] = pipeline.decision_function( X_test_time[test_idx] ) #c_searchlight_data[test_inds,:])
                #fold_scores.append(pipeline.score(X_test_time[test_idx], y_train[test_idx]))
            if any(np.isnan(y_predict)):
                "c"+2 # no reason any nan should be left, crash if true
            trial_prob[f, tt] = np.corrcoef(y_train, y_predict)[0,1]
            trial_predict[:, f, tt] = y_predict
            #trial_prob[t_train, t_test] = np.mean(fold_scores)
    
    results['train_time_point'] = t
    results['trial_prob'] = trial_prob
    results['trial_predict'] = trial_predict
    
    return results





    
# - - - - - - 
# JOINT P versions


#decoding_all_chans
def decoding_JPprediction_parallel(t, tfr_data_full, Y, meta_df, jointP, num_permutations=1):
    # -- pull out current time point from tfr_data
    tfr_data = np.squeeze(tfr_data_full[:,:,:,t]) # OLD tfr dims: trial x chan x freq x time
    # NEW tfr dims: trial x chan x freq (3D)
    accuracy = np.zeros((tfr_data.shape[2], num_permutations)) # freq x num_permutations
    loss = np.zeros((tfr_data.shape[2], num_permutations)) # freq x num_permutations
    kl_divergence = np.zeros((tfr_data.shape[2], num_permutations)) # freq x num_permutations
    predicted_proba = np.zeros((tfr_data.shape[0],jointP.shape[1], tfr_data.shape[2],num_permutations)) # trial x class x freq x perm
    predicted_class = np.zeros((tfr_data.shape[0],tfr_data.shape[2],num_permutations)) # trial x freq x perm
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='newton-cholesky', max_iter=1000)) # previously used lbfgs # Standardize features by removing the mean and scaling to unit variance
    # I believe n-c gives L2 penalty which is ridge ??
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data.shape[2]):
        for n_p in np.arange(num_permutations):
            y_pred_proba = cross_val_predict(pipeline, tfr_data[:,:,f], Y, groups = groups, cv = gkf, method='predict_proba') 
            y_pred_class = np.argmax(y_pred_proba, axis=1) # Derive predicted classes by taking the argmax of probabilities
            predicted_proba[:,:,f,n_p] = y_pred_proba
            predicted_class[:,f,n_p] = y_pred_class
            
            # Compute classification metrics: accuracy and log loss
            accuracy[f,n_p] = sklearn.metrics.accuracy_score(Y, y_pred_class)
            loss[f,n_p] = sklearn.metrics.log_loss(Y, y_pred_proba)
            
            # Calculate the KL divergence for each sample and then take the mean.
            # KL divergence: sum_i [ jointP * log(jointP / y_pred_proba) ] # a true P (jointP) and approx. Q (y_pred_proba)
            epsilon = 1e-12 # Adding a small epsilon to y_pred_proba to avoid log(0) issues.
            kl_divergence[f,n_p] = np.mean(np.sum(jointP * np.log(jointP / (y_pred_proba + epsilon)), axis=1))
            
    if num_permutations <= 1:
        accuracy = np.squeeze(accuracy) # now 1D vec (frequency)
        loss = np.squeeze(loss)
        kl_divergence = np.squeeze(kl_divergence)
        predicted_proba = np.squeeze(predicted_proba)
        predicted_class = np.squeeze(predicted_class)
    #trial_prob = np.mean(trial_prob, axis=2) # average over permutations
    
    results = {
                'accuracy': accuracy,
                'log_loss': loss,
                'kl_divergence': kl_divergence,
                'predicted_proba': predicted_proba,
                'predicted_class': predicted_class,
                'time_point': t
              }
    
    return results


def bootstrap_jp(ii, tfr_data_trialXchan, trial_order_perm, Y, pipeline, groups, gkf):
    # bootstrap
    np.random.seed(ii)
    np.random.shuffle(trial_order_perm) # shuffle dim 0 to randomize trial labels
    # run prediction with shuffled labels (trials)
    y_pred_proba_perm = cross_val_predict(pipeline, tfr_data_trialXchan[trial_order_perm,:], Y, groups = groups, cv = gkf, method='predict_proba') 
    
    return {'accuracy_perm': sklearn.metrics.accuracy_score(Y, np.argmax(y_pred_proba_perm, axis=1))}
#decoding_all_chans
def decoding_JPprediction_bootstrap(tfr_data, Y, meta_df, jointP, num_cores=1):
    # -- pull out current time point from tfr_data
    #tfr_data = np.squeeze(tfr_data_full[:,:,:,t]) # OLD tfr dims: trial x chan x freq x time
    # NEW tfr dims: trial x chan x freq (3D)
    accuracy = np.zeros((tfr_data.shape[2],tfr_data.shape[3])) # freq x num_permutations
    loss = np.zeros((tfr_data.shape[2],tfr_data.shape[3])) # freq x num_permutations
    kl_divergence = np.zeros((tfr_data.shape[2],tfr_data.shape[3])) # freq x num_permutations
    chance_val = np.zeros((tfr_data.shape[2],tfr_data.shape[3]))
    predicted_proba = np.zeros((tfr_data.shape[0],jointP.shape[1], tfr_data.shape[2],tfr_data.shape[3]))
    predicted_class = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3]))
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='newton-cholesky', max_iter=1000)) # previously used lbfgs # Standardize features by removing the mean and scaling to unit variance
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for t in np.arange(tfr_data.shape[3]):
        for f in np.arange(tfr_data.shape[2]):
            y_pred_proba = cross_val_predict(pipeline, tfr_data[:,:,f,t], Y, groups = groups, cv = gkf, method='predict_proba') 
            y_pred_class = np.argmax(y_pred_proba, axis=1) # Derive predicted classes by taking the argmax of probabilities
            predicted_proba[:,:,f,t] = y_pred_proba
            predicted_class[:,f,t] = y_pred_class
            
            # Compute classification metrics: accuracy and log loss
            accuracy[f,t] = sklearn.metrics.accuracy_score(Y, y_pred_class)
            loss[f,t] = sklearn.metrics.log_loss(Y, y_pred_proba)
            
            # Calculate the KL divergence for each sample and then take the mean.
            # KL divergence: sum_i [ jointP * log(jointP / y_pred_proba) ] # a true P (jointP) and approx. Q (y_pred_proba)
            epsilon = 1e-12 # Adding a small epsilon to y_pred_proba to avoid log(0) issues.
            kl_divergence[f,t] = np.mean(np.sum(jointP * np.log(jointP / (y_pred_proba + epsilon)), axis=1))
            
            # -- bootstrapping
            bootstrap = Parallel(n_jobs=num_cores, verbose=2)( delayed(bootstrap_jp)(ii, tfr_data[:,:,f,t], np.arange(tfr_data.shape[0]), Y, pipeline, groups, gkf) for ii in range(10000) )
            accuracy_perm = np.zeros(10000)
            for b in np.arange(len(bootstrap)):
                accuracy_perm[b] = bootstrap[b]['accuracy_perm']
            chance_val[f,t] = np.nanmean(accuracy_perm) # chance value for this freq band and time point
    
    results = {
                'accuracy': accuracy,
                'chance_values': chance_val,
                'log_loss': loss,
                'kl_divergence': kl_divergence,
                'predicted_proba': y_pred_proba,
                'predicted_class': y_pred_class
              }
    
    return results



# [center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_data, tfr_data]
def searchlight_JPprediction_parallel(t, inputs, jointP, num_permutations=1):
    time_range_rad = 4 # using +/- 2 in preparation for downsampling from 512 to 64 (div by 8)
    # variables inside the function
    #      0             1            2               3        4     5        6
    # [center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_df, tfr_data]
    chan_idxs = inputs[3]
    chan_idxs.append(inputs[1])
    meta_df = inputs[5]
    tfr_data_full = inputs[6] # tfr dims: [0] trial by [1] chn by [2] freq by [3] time
    #print(tfr_data_full.shape)
    #tfr_data_full = tfr_data_full[:,chan_idxs,:,:] # THIS IS DONE OUTSIDE THE FUNCITON NOW
    # -- pull out current time WINDOW from tfr_data
    tfr_data = tfr_data_full[:,:,:,max(0,t):min(tfr_data_full.shape[3],t+time_range_rad)] # shape is [trial, chans, freq, time]
    del tfr_data_full # delete so save some memory space
    #tfr_data = np.squeeze(tfr_data_full[:,:,:,t]) # tfr dims: trial x chan x freq x time
    transposed_tfr_data = np.transpose(tfr_data, (0, 2, 1, 3)) # tfr OLD dims: trial x chan x freq x time ... tfr NEW dims: trial x freq x chan x time
    tfr_data_T_reshaped = transposed_tfr_data.reshape(transposed_tfr_data.shape[0], transposed_tfr_data.shape[1], -1) # combine chans and time
    # NEW tfr dims: trial x freq x chans+time (3D)
    del tfr_data
    
    accuracy = np.zeros((tfr_data_T_reshaped.shape[1], num_permutations)) # freq x num_permutations
    loss = np.zeros((tfr_data_T_reshaped.shape[1], num_permutations)) # freq x num_permutations
    kl_divergence = np.zeros((tfr_data_T_reshaped.shape[1], num_permutations)) # freq x num_permutations
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='newton-cholesky', max_iter=1000)) # previously used lbfgs # Standardize features by removing the mean and scaling to unit variance
    # I believe n-c gives L2 penalty which is ridge ??
    
    Y = inputs[4]
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data_T_reshaped.shape[1]):
        for n_p in np.arange(num_permutations):
            y_pred_proba = cross_val_predict(pipeline, tfr_data_T_reshaped[:,f,:], Y, groups = groups, cv = gkf, method='predict_proba') 
            # Derive predicted classes by taking the argmax of probabilities
            y_pred_class = np.argmax(y_pred_proba, axis=1)
            
            # Compute classification metrics: accuracy and log loss
            accuracy[f,n_p] = sklearn.metrics.accuracy_score(Y, y_pred_class)
            loss[f,n_p] = sklearn.metrics.log_loss(Y, y_pred_proba)
            
            # Calculate the KL divergence for each sample and then take the mean.
            # KL divergence: sum_i [ jointP * log(jointP / y_pred_proba) ]
            epsilon = 1e-12 # Adding a small epsilon to y_pred_proba to avoid log(0) issues.
            kl_divergence[f,n_p] = np.mean(np.sum(jointP * np.log(jointP / (y_pred_proba + epsilon)), axis=1))
    
    if num_permutations <= 1:
        accuracy = np.squeeze(accuracy) # now 1D vec (frequency)
        loss = np.squeeze(loss)
        kl_divergence = np.squeeze(kl_divergence)
    #trial_prob = np.mean(trial_prob, axis=2) # average over permutations
    
    results = {
                'accuracy': accuracy,
                'log_loss': loss,
                'kl_divergence': kl_divergence,
                'time_point': t,
                'num_features': tfr_data_T_reshaped.shape[2]
              }
    
    del tfr_data_T_reshaped
    
    return results # save channel level output outside parallel loop after adding time back in


#decoding_all_chans
def crosstemporal_decoding_JPprediction_parallel(t, tfr_data_full, y_train, meta_df, jointP):
    # input t is the TRAIN timing point
    # -- pull out current time point from tfr_data
    X_train_data = np.squeeze(tfr_data_full[:,:,:,t]) # tfr dims: trial x chan x freq x time
    # NEW tfr dims: trial x chan x freq (3D)
    tfr_test_data = tfr_data_full # tfr dims: trial x chan x freq x time
    
    accuracy = np.zeros((tfr_data_full.shape[2], tfr_data_full.shape[3])) # freq x time 
    loss = np.zeros((tfr_data_full.shape[2], tfr_data_full.shape[3])) # freq x time 
    kl_divergence = np.zeros((tfr_data_full.shape[2], tfr_data_full.shape[3])) # freq x time 
    trial_proba = np.zeros((len(y_train), len(np.unique(y_train)), tfr_data_full.shape[2], tfr_data_full.shape[3])) # trials x freq x time x num_classes
    trial_pred_class = np.zeros((len(y_train), tfr_data_full.shape[2], tfr_data_full.shape[3])) # trials x num_classes x freq x time
    
    # now do the prediction
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='newton-cholesky', max_iter=1000)) # LinearRegression()) # Standardize features by removing the mean and scaling to unit variance
    
    # run decoding within block
    blk_array = np.asarray(meta_df.block) # np.asarray(tfr.metadata.block)
    groups = blk_array # shoudl work with unequal groups
    gkf = GroupKFold(n_splits=7) # I think it needs to be generated this way for cross_val_predict to work
    
    for f in np.arange(tfr_data_full.shape[2]):
        for tt in np.arange(tfr_data_full.shape[3]):
            X_test_time = tfr_test_data[:,:,f,tt] # dims: trial x chan
            y_pred_proba = np.ones((len(y_train), len(np.unique(y_train)))) * np.nan # dims: trial x num_classes
            y_pred_class = np.ones(len(y_train)) * np.nan # dims: trial
            for train_idx, test_idx in gkf.split(X_train_data[:,:,f], y_train, groups):
                # train_idx will be a list of all train indices ... test_idx will be a list of all test indices
                pipeline.fit(X_train_data[train_idx,:,f], y_train[train_idx]) #, method='predict_proba')
                y_pred_proba[test_idx,:] = pipeline.predict_proba( X_test_time[test_idx,:] ) #c_searchlight_data[test_inds,:])
                y_pred_class[test_idx] = np.argmax(y_pred_proba[test_idx,:], axis=1) 
            
            trial_proba[:, :, f, tt] = y_pred_proba # trials x num_classes x freq x time 
            trial_pred_class[:, f, tt] = y_pred_class # trials x num_classes x freq x time
            if np.any(np.isnan(y_pred_proba)): 
                "c"+2 # no reason any nan should be left, crash if true
            if np.any(np.isnan(y_pred_class)):
                "c"+2 # no reason any nan should be left, crash if true
            # Compute classification metrics: accuracy and log loss
            accuracy[f,tt] = sklearn.metrics.accuracy_score(y_train, y_pred_class)
            loss[f,tt] = sklearn.metrics.log_loss(y_train, y_pred_proba)
            # Calculate the KL divergence for each sample and then take the mean.
            # KL divergence: sum_i [ jointP * log(jointP / y_pred_proba) ]
            epsilon = 1e-12 # Adding a small epsilon to y_pred_proba to avoid log(0) issues.
            kl_divergence[f,tt] = np.mean(np.sum(jointP * np.log(jointP / (y_pred_proba + epsilon)), axis=1))
    
    results = {
                'accuracy': accuracy,
                'log_loss': loss,
                'kl_divergence': kl_divergence,
                'trial_proba': trial_proba,
                'trial_pred_class': trial_pred_class,
                'train_time_point': t
              }
    
    return results



# elif to_predict == "stateContrast":
#     Y = tfr.metadata.pSpP_sE.values
#     task_accuracy = tfr.metadata.task_accuracy.values
#     state_switch = tfr.metadata.pSpP_sE_switch.values
    
# if not( os.path.exists(output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__rAAA.npy') ):
#     #decoding_prediction(tfr, output_path, sub, Y, to_predict, epoch, dkey, num_permutations=num_perms, n_jobs=1) # RUN DECODING
#     # ---- using joblib
#     meta_df = tfr.metadata
#     tfr_data = tfr.data 
    
#     if to_predict != "jointP": #                                                               t, tfr_data_full, y, meta_df, num_permutations=1
#         results = Parallel(n_jobs=num_cores, verbose=2)( delayed(decoding_prediction_parallel)(i, tfr_data, Y, meta_df, num_permutations=num_perms) for i in range(len(tfr.times)) )
#         # results keys: 't', 'trial_prob', 'trial_predict', (optional) 'alpha025', alpha05
        
#         if to_predict != "stateContrast": 
#             # -- reformat results
#             c_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             for t in np.arange(len(results)):
#                 c_trial_prob[:,t] = results[t]['trial_prob']
#             if num_perms <= 1:
#                 np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__r.npy'), c_trial_prob)
#             else:
#                 np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__r__{num_permutations}permutations.npy'), c_trial_prob)
            
#         else:
#             # if running state contrast, we need to group performance by accuracy and switch
#             # -- reformat results
#             correct_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             incorrect_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             repeat_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             switch_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             CminusI_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             RminusS_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
#             for t in np.arange(len(results)):
#                 # -- now split by task accuracy before correlating
#                 tmp_correct = results[t]['trial_predict'][(task_accuracy==1),:]
#                 tmp_incorrect = results[t]['trial_predict'][(task_accuracy==0),:]
#                 for f in range(tfr_data.shape[2]):
#                     correct_trial_prob[f,t] = np.corrcoef(tmp_correct[:,f], Y[(task_accuracy==1)])[0,1]
#                     incorrect_trial_prob[f,t] = np.corrcoef(tmp_incorrect[:,f], Y[(task_accuracy==0)])[0,1]
#                     CminusI_trial_prob[f,t] = correct_trial_prob[f,t] - incorrect_trial_prob[f,t]
#                 # -- now split by state switch before correlating
#                 tmp_repeat = results[t]['trial_predict'][(state_switch==0),:]
#                 tmp_switch = results[t]['trial_predict'][(state_switch==1),:]
#                 for f in range(tfr_data.shape[2]):
#                     repeat_trial_prob[f,t] = np.corrcoef(tmp_repeat[:,f], Y[(state_switch==0)])[0,1]
#                     switch_trial_prob[f,t] = np.corrcoef(tmp_switch[:,f], Y[(state_switch==1)])[0,1]
#                     RminusS_trial_prob[f,t] = repeat_trial_prob[f,t] - switch_trial_prob[f,t]
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-correct__r.npy'), correct_trial_prob)
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-incorrect__r.npy'), incorrect_trial_prob)
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-repeat__r.npy'), repeat_trial_prob)
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-switch__r.npy'), switch_trial_prob)
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-CminusI__r.npy'), CminusI_trial_prob)
#             np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-RminusS__r.npy'), RminusS_trial_prob)

# print('-------')
# print("loading in full results to generate plots...")
# print('-------')
# if to_predict != "jointP":
#     if to_predict != "stateContrast":
#         c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__r.npy'))
#         if num_perms==1:
#             c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
#     else:
#         correct_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-correct__r.npy') )
#         incorrect_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-incorrect__r.npy') )
#         repeat_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-repeat__r.npy') )
#         switch_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-switch__r.npy') )
#         CminusI_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-CminusI__r.npy') )
#         RminusS_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-RminusS__r.npy') )
#     c_vmin = -.25
#     c_vmax = .25
#     c_center = 0
# else:        
#     c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__accuracy.npy'))
#     if num_perms==1:
#         c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
#     c_vmin = 0.15
#     c_vmax = .35
#     c_center = .25

# if to_predict != "stateContrast":
#     # -- make a plot of decoding results (y-axis=freq x-axis=time)
#     plot_df = pd.DataFrame(c_trial_prob, index=freqs, columns=times)
#     ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=np.round(freqs,3), 
#                     cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center)
#     # Downsample the ticks: Keep only every 10th label
#     ticks = ax.get_xticks()
#     labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
#     # Assign original label text to the indices we want to keep
#     for i in range(0, len(ticks), 26):
#         if i < len(ticks):
#             labels[i] = ax.get_xticklabels()[i].get_text()
#     # Apply the downsampled ticks & labels
#     ax.set_xticks(ticks[::26])
#     ax.set_xticklabels(labels[::26], rotation=45, ha='right')
#     plt.xlabel("time point")
#     plt.ylabel("frequency bin")
#     plt.title("sub-"+sub)
#     plt.show()
#     if to_predict != "jointP":
#         plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__r__plot-512Hz.png'))
#     else:
#         plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__accuracy__plot-512Hz.png'))
#     plt.close()
# else:
#     sc_dict = {"correct":correct_trial_prob,
#                 "incorrect":incorrect_trial_prob,
#                 "repeat":repeat_trial_prob,
#                 "switch":switch_trial_prob,
#                 "CminusI":CminusI_trial_prob,
#                 "RminusS":RminusS_trial_prob}
#     for sc in sc_dict.keys():
#         c_trial_prob = sc_dict[sc]
#         # -- make a plot of decoding results (y-axis=freq x-axis=time)
#         plot_df = pd.DataFrame(c_trial_prob, index=freqs, columns=times)
#         ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=np.round(freqs,3), 
#                         cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center)
#         # Downsample the ticks: Keep only every 10th label
#         ticks = ax.get_xticks()
#         labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
#         # Assign original label text to the indices we want to keep
#         for i in range(0, len(ticks), 26):
#             if i < len(ticks):
#                 labels[i] = ax.get_xticklabels()[i].get_text()
#         # Apply the downsampled ticks & labels
#         ax.set_xticks(ticks[::26])
#         ax.set_xticklabels(labels[::26], rotation=45, ha='right')
#         plt.xlabel("time point")
#         plt.ylabel("frequency bin")
#         plt.title("sub-"+sub)
#         plt.show()
#         plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r__plot-512Hz.png'))
#         plt.close()
