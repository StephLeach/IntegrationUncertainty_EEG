"""
Quantum EEG Preprocessing script
    authors: Stephanie C Leach
    affiliations: University of Iowa, IA, Dept. of Psychological and Brain Sciences
    contact information:
        lab phone: (319) 467 - 0590
        lab email: psyc-hwang-lab@uiowa.edu
Overview of sections
    setup - generate paths and subject list and then loop through subjects
    1. load raw data
    2. high and low pass filter the data
        * high pass of 0.2 Hz
        * low pass of 50 Hz
    3. plot and inspect filtered data for bad channels
        * manually mark bad channels to remove at this point
    4. epoch data
    5. inspect and reject epochs with high emg (muscle) activity or drift
    6. run ICA on the epoched data (task data only)
        * will view ICs and manually reject artefactual ICs
    7. inspect and reject remaining bad epochs (blinks, saccades, etc.)
    8. re-reference data (avg. re-ref

script link: [add later]

"""
# Start by importing functions we will need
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
from mne.stats import permutation_cluster_1samp_test
from autoreject import AutoReject
from autoreject import get_rejection_threshold
from autoreject import Ransac
try:
    import mne_icalabel
    from mne_icalabel import label_components
except:
    print("could not load ica label or label components")
import numpy as np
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
from sklearn.linear_model import LinearRegression
import scipy
import scipy.stats as stats
from scipy.special import logit
from scipy.stats import entropy #this looks right https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html
from scipy.spatial import distance
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split, ShuffleSplit, cross_val_score, cross_val_predict, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, cross_val_predict
from joblib import Parallel, delayed
#from sklearn.utils.parallel import Parallel, delayed
from itertools import product
from scipy.ndimage import label
#import joblib
### this is necessary when using joblib to avoid parallelization issues
import warnings

plt.ion()

def init_argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess EEG data from subject",
        usage="[subject] [OPTIONS] ... ",
    )
    parser.add_argument("subject", help="5-digit subject ID if you only want to run 1 subject ... ALL if you want to run all subjects",
                        default="*")
    #parser.add_argument("--subj", help="5-digit subject number if you only want to run 1 subject")
    parser.add_argument("--run_comp_model",
                        help="run computational model on behavioral data, default is false",
                        default=False, action="store_true")
    parser.add_argument("--preproc",
                        help="preprocess eeg data, default is false",
                        default=False, action="store_true")
    
    parser.add_argument("--run_tf",
                        help="run time frequency, default is false",
                        default=False, action="store_true")
    
    parser.add_argument("--run_tf_modulation",
                        help="run time frequency, default is false",
                        default=False, action="store_true")
    
    parser.add_argument("--run_decoding",
                        help="run decoding on time frequency, default is false",
                        default=False, action="store_true") 
    parser.add_argument("--compare_JP_n_H",
                        help="run compare_JP_n_H correlation, default is false",
                        default=False, action="store_true")
    parser.add_argument("--searchlight",
                        help="run searchlight version of decoding on time frequency, default is false",
                        default=False, action="store_true")
    parser.add_argument("--run_crosstemporal_decoding",
                        help="run decoding on time frequency, default is false",
                        default=False, action="store_true")
    
    parser.add_argument("--ttest",
                        help="run time frequency ttests, default is false",
                        default=False, action="store_true")
    parser.add_argument("--run_tf_model",
                        help="run time frequency model stats, default is false",
                        default=False, action="store_true")
    parser.add_argument("--gen_tf_plots",
                        help="run time frequency model stats, default is false",
                        default=False, action="store_true")
    
    parser.add_argument("--run_rsa",
                        help="run rsa on time frequency, default is false",
                        default=False, action="store_true")
    parser.add_argument("--gen_vis_erp_plots",
                        help="create and display primary visual erp plots, default is false",
                        default=False, action="store_true")
    parser.add_argument("--to_predict",
                        help=" state | color | task | entropy")
    
    parser.add_argument("--gen_master_df", default=False, action="store_true")
    
    return parser
#
# -------------------------------------------------------------
# ------------------------ Set Options ------------------------ 
# -------------------------------------------------------------
#generate_plots = False
parser = init_argparse()
args = parser.parse_args(sys.argv[1:])
#generate_plots = args.generate_plots
subj_opt = args.subject

high_pass = 0.1 #01 # in Hz
low_pass = 48.0 # in Hz
pre_ica_reject_dict = {'eeg': 450e-6, 'eog':500e-6, 'emg': 1000e-6} # in Volts (e-6 converts from microvolts to volts)

epo_baseline = None #(-0.8, -0.3) # in seconds
epo_reject_dict = {'eeg': 125e-6} # in Volts (e-6 converts from microvolts to volts)

# -------------------------------------------------------------
# --------------------------- SETUP ---------------------------
# -------------------------------------------------------------
if os.path.exists('/data/backed_up'):
    output_path = '/data/backed_up/shared/TRIIMS/eeg/preproc/'
    raw_bids = '/data/backed_up/shared/TRIIMS/eeg/BIDS/'
    raw_behav = '/data/backed_up/shared/TRIIMS/eeg/CSVs/'
    model_dir = '/data/backed_up/shared/TRIIMS/eeg/model_data/'


trigDict = {'startSaveflag':bytes([201]), 'stopSaveflag':bytes([255]), 'blockEnd':203, 
            'state':{1:{ 1:{'easy':151, 'med':153, 'hard':155, 'harder':157, 'hardest':159}, -1:{'easy':161, 'med':163, 'hard':165, 'harder':167, 'hardest':169} }, 
                    -1:{ 1:{'easy':171, 'med':173, 'hard':175, 'harder':177, 'hardest':179}, -1:{'easy':181, 'med':183, 'hard':185, 'harder':187, 'hardest':189} } }, # grab diff codes depending on state 1 or -1 and cue 1(B) or -1(R)
            'delay':199,  
            'target':{'face':{'female':{'landscape':119, 'city':117}, 'male':{'landscape':139, 'city':137}}, 
                    'scene':{'female':{'landscape':219, 'city':217}, 'male':{'landscape':239, 'city':237}}}, 
            'resp':{0:121, 1:123, 2:129, 3:127, -1:109, 'r':141 , 'y':143},  
            'feedback_ITI':{0:103 , 1:107}}

cue_codes = {'state0/yellow/easy':151, 'state0/yellow/med':153, 'state0/yellow/hard':155, 'state0/yellow/harder':157,'state0/yellow/hardest':159, 
            'state1/yellow/easy':171, 'state1/yellow/med':173, 'state1/yellow/hard':175, 'state1/yellow/harder':177,'state1/yellow/hardest':179, 
                'state0/red/easy':161, 'state0/red/med':163, 'state0/red/hard':165, 'state0/red/harder':167,'state0/red/hardest':169,
                'state1/red/easy':181, 'state1/red/med':183, 'state1/red/hard':185, 'state1/red/harder':187,'state1/red/hardest':189}
stim_codes = {'face/female/landscape':119, 'face/male/landscape':139, 'face/female/city':117, 'face/male/city':137,
            'scene/female/landscape':219, 'scene/male/landscape':239, 'scene/female/city':217, 'scene/male/city':237}
resp_codes =  {'female':121, 'male':123, 'landscape':129, 'city':127, 'noresp':109, 'red':141 , 'yellow':143}
feedback_codes = {'correct':107, 'incorrect':103}

state_codes = {'state0': [151, 153, 155, 157, 161, 163, 165, 167], 
                   'state1': [171, 173, 175, 177, 181, 183, 185, 187]}
color_codes = {'yellow':[151, 153, 155, 157, 171, 173, 175, 177], 
                'red': [161, 163, 165, 167, 181, 183, 185, 187] }
amb_codes = {'easy':[151, 161, 171, 181], 'med':[153, 163, 173, 183], 
                'hard':[155, 165, 175, 185], 'hardest':[157, 167, 177, 187]}
target_codes = {'face':[119, 117, 139, 137], 'scene':[219, 217, 239, 237]}
gender_codes = {'female': [119, 117, 219, 217], 'male':[139, 137, 239, 237]} 
scene_codes = {'landscape':[119, 139, 219, 239], 'city':[117, 137, 217, 237]}


# ----------------------------- TEMPORARY generate master df based on usable subject
if args.gen_master_df:
    subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
    
    for epoch in ['cue','feed']:
        master_all_trls = []
        master_onlyU_trls = []
        for sub in subid_list:
            # -- load full dataframe with trial-level info
            cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
            # fix color belief
            c_cU = 1 - np.abs(cur_df['pSpP_cE'] - 0.5)*2
            cur_df['pSpP_cU'] = c_cU
            # adjust state belief the same way to be safe
            c_sU = 1 - np.abs(cur_df['pSpP_sE'] - 0.5)*2
            cur_df['pSpP_sU'] = c_sU
            # add state derivative
            sE = np.asarray(cur_df['pSpP_sE'])
            cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
            sE_c = sE - 0.5
            switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
            sE_switch = np.zeros(len(cur_df))
            sE_switch[switch_indices] = 1
            cur_df['pSpP_sE_switch'] = sE_switch
            cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
            cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
            master_all_trls.append( cur_df )
            # subset after adding to concat list
            cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next']]
            
            # -- load epoch file
            epo_eeg = mne.read_epochs(os.path.join(output_path, "ICA_1HzCopy", f"sub-{sub}_task-Quantum_{epoch}_eeg-epo.fif"))
            epo_eeg.info['bads']=[] # make sure no channels are marked as bad
            
            # -- ONLY USABLE trials
            epo_eeg.drop_bad() # DROP BAD EPOCHS
            epo_meta_u = epo_eeg.metadata
            epo_meta_u = pd.merge(epo_meta_u, cur_df, on=['subject','block','trial'], how='left')
            master_onlyU_trls.append( epo_meta_u )
        
        df_all = pd.concat( master_all_trls )
        df_use = pd.concat( master_onlyU_trls )
        
        df_all.to_csv( os.path.join(model_dir,f"master_eeg_df__epoch-{epoch}__alltrials.csv") )
        df_use.to_csv( os.path.join(model_dir,f"master_eeg_df__epoch-{epoch}__usabletrials.csv") )

        df_all.to_csv( os.path.join("/mnt/cifs/rdss/rdss_kahwang/Quantum_Task/",f"master_eeg_df__epoch-{epoch}__alltrials.csv") )
        df_use.to_csv( os.path.join("/mnt/cifs/rdss/rdss_kahwang/Quantum_Task/",f"master_eeg_df__epoch-{epoch}__usabletrials.csv") )




# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - - - - Run Comp Model  - - - - - - - - - - - - - - - - - - - - - - 
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
if args.run_comp_model:
    subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
    
    for subj_opt in subid_list:
    
        # ----- put subject data in model input format
        if os.path.exists(os.path.join(model_dir,("sub-"+subj_opt+"_tState.npy"))):
            os.remove(os.path.join(model_dir,("sub-"+subj_opt+"_tState.npy")))
        if os.path.exists(os.path.join(model_dir,("sub-"+subj_opt+"_tProp.npy"))):
            os.remove(os.path.join(model_dir,("sub-"+subj_opt+"_tProp.npy")))
        if os.path.exists(os.path.join(model_dir,("sub-"+subj_opt+"_tResp.npy"))):
            os.remove(os.path.join(model_dir,("sub-"+subj_opt+"_tResp.npy")))
        if os.path.exists(os.path.join(model_dir,("sub-"+subj_opt+"_tTask.npy"))):
            os.remove(os.path.join(model_dir,("sub-"+subj_opt+"_tTask.npy")))
        format_subj_data_for_model_input(subj_opt, raw_bids, model_dir)

        # ----- load input data for this subject
        print("\nloading files for subject",str(subj_opt))
        # load current subject input DATA files
        c_tState = np.load(os.path.join(model_dir,("sub-"+subj_opt+"_tState.npy")))
        c_tProp = np.load(os.path.join(model_dir,("sub-"+subj_opt+"_tProp.npy")))
        c_tResp = np.load(os.path.join(model_dir,("sub-"+subj_opt+"_tResp.npy")))
        c_tTask = np.load(os.path.join(model_dir,("sub-"+subj_opt+"_tTask.npy")))
        cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+subj_opt+'_dataframe.csv'))
        cur_df['tState'] = c_tState
        cur_df['tProp'] = c_tProp
        cur_df['tResp'] = c_tResp
        cur_df['tTask'] = c_tTask
        
        state_task_acc = cur_df.groupby(['state_switch','task'])['target_accuracy'].mean().reset_index()
        task_acc = state_task_acc[state_task_acc['state_switch']==0]
        face_err_rate = round(1-task_acc[task_acc['task']=='face'].target_accuracy[0], 2)
        scene_err_rate = round(1-task_acc[task_acc['task']=='scene'].target_accuracy[1], 2)
        print("face task error rate: ", face_err_rate, "\t range: ", max(face_err_rate-0.05,0), " to ", face_err_rate+0.05, "\tnum steps: ", min((face_err_rate+0.05)*100, 11))
        print("scene task error rate: ", scene_err_rate, "\t range: ", max(scene_err_rate-0.05,0), " to ", scene_err_rate+0.05, "\tnum steps: ", min((scene_err_rate+0.05)*100, 11))
        
        # ----- run mpe model 
        if os.path.exists(os.path.join(model_dir,("sub-"+subj_opt+"_pState_pPercept_outputs.p"))):
            print("\tMPE Model already generated for this subject... moving on")
            with open(os.path.join(model_dir,("sub-"+subj_opt+"_pState_pPercept_outputs.p")), 'rb') as handle:
                mpe_model_dict=pickle.load(handle)
        else:
            print("\tRunning MPE (pSpP) Model now...")
            jd, sE, tE, mDist, pRange, cE = MPEModel(c_tState, c_tProp, c_tResp, 
                                                    fter=np.linspace(max(face_err_rate-0.05,0), (face_err_rate+0.05), int(min((face_err_rate+0.05)*100, 11)), endpoint=True), 
                                                    ster=np.linspace(max(scene_err_rate-0.05,0), (scene_err_rate+0.05), int(min((scene_err_rate+0.05)*100, 11)), endpoint=True))
            mpe_model_dict={'jd':jd, 'sE':sE, 'tE':tE, 'mDist':mDist, 'pRange':pRange, 'cE':cE} # save outputs in a dictionary
            with open(os.path.join(model_dir,("sub-"+subj_opt+"_pState_pPercept_outputs.p")), 'wb') as handle:
                pickle.dump(mpe_model_dict, handle, protocol=4) #pickle.HIGHEST_PROTOCOL)
            
        # -- generate model beliefs
        s_jd = np.sum(mpe_model_dict['jd'], axis=0)
        s_pRange = mpe_model_dict['pRange']
        s_theta = [s_pRange['lfsp'][np.argmax(np.sum(s_jd,axis=(1,2,3,4)))], 
                    s_pRange['lfip'][np.argmax(np.sum(s_jd,axis=(0,2,3,4)))], 
                    s_pRange['fter'][np.argmax(np.sum(s_jd,axis=(0,1,3,4)))], 
                    s_pRange['ster'][np.argmax(np.sum(s_jd,axis=(0,1,2,4)))], 
                    s_pRange['diff_at'][np.argmax(np.sum(s_jd,axis=(0,1,2,3,)))]]
        #                      ModelBeliefGeneration(thetas, tState, tProp, tResp, use_pState, use_pPercept)
        sE_belief, tE_belief, cE_belief = ModelBeliefGeneration(s_theta, c_tState, c_tProp, c_tResp, True, True)
        cur_df['pSpP_sE'] = sE_belief[:,0] # add probability it is state 0 # on 10/22/26 changed [:,1] to [:,0]
        cur_df['pSpP_tE'] = tE_belief # probability task 0 (face)
        cur_df['pSpP_cE'] = cE_belief # probability color 0 (yellow)
        # save beliefs
        with open(os.path.join(model_dir,("sub-"+subj_opt+"_pSpP_belief-state.p")), 'wb') as handle:
            pickle.dump(sE_belief, handle, protocol=4)
        with open(os.path.join(model_dir,("sub-"+subj_opt+"_pSpP_belief-task.p")), 'wb') as handle:
            pickle.dump(tE_belief, handle, protocol=4)
        with open(os.path.join(model_dir,("sub-"+subj_opt+"_pSpP_belief-color.p")), 'wb') as handle:
            pickle.dump(cE_belief, handle, protocol=4)
        
        # entropy for MPE model
        pSpP_t_entropy, pSpP_t_entropy_change = calc_entropy(sE_belief, cE_belief)
        cur_df['pSpP_entropy'] = pSpP_t_entropy 
        #cur_df['pSpP_entropyChange'] = pSpP_t_entropy_change 
        
        c_sE = sE_belief[:,1] # [:,1] = probability state 1 
        c_tE = tE_belief # 1 - tE ... because tE = probability task 0 ... we want probability task 1 # on 10/22/26 removed 1 -
        c_cE = cE_belief
        # prediction error
        c_sPE = np.abs(c_tState - sE_belief[:,1]) # [:,1] = probability state 1 
        c_tPE = np.abs(c_tTask - (tE_belief))  # 1 - tE ... because tE = probability task 0 ... we want probability task 1 # on 10/22/26 removed 1 -
        c_cPE = np.abs(c_tProp.copy().round() - cE_belief)
        cur_df['pSpP_sE_PE'] = c_sPE
        cur_df['pSpP_tE_PE'] = c_tPE
        cur_df['pSpP_cE_PE'] = c_cPE
        # uncertainty/entropy
        c_sU = np.max(sE_belief[:,1]) - np.abs(sE_belief[:,1] - 0.5)*2  
        c_tU = np.max(tE_belief) - np.abs(tE_belief - 0.5)*2 
        c_cU = np.max(cE_belief) - np.abs(cE_belief - 0.5)*2
        cur_df['pSpP_sU'] = c_sU
        cur_df['pSpP_tU'] = c_tU
        cur_df['pSpP_cU'] = c_cU
        
        # -- save df with pSpP model estimates
        cur_df.to_csv(os.path.join(model_dir, 'sub-'+subj_opt+'_dataframe_model-pSpP.csv'))

        # ----- make plots
        # -- model estimates
        gen_model_plots(c_tState, c_tTask, c_tProp, c_sE, c_tE, c_cE, os.path.join(model_dir,(subj_opt+"_param-ModelEstimates_model-pSpP.png")), c_tResp)
        # -- prediction error
        gen_model_plots(c_tState, c_tTask, c_tProp, c_sPE, c_tPE, c_cPE, os.path.join(model_dir,(subj_opt+"_param-PredictionError_model-pSpP.png")), c_tResp, alpha_val=0.5, alpha_diff=10)
        # -- uncertainty/entropy
        gen_model_plots(c_tState, c_tTask, c_tProp, c_sU, c_tU, c_cU, os.path.join(model_dir,(subj_opt+"_param-UncertaintyEntropy_model-pSpP.png")), c_tResp, c_entropy=pSpP_t_entropy, alpha_val=0.5, alpha_diff=10)
        
        # -- theta parameters
        pRange_keys = ['lfsp', 'lfip', 'fter', 'ster', 'diff_at']
        pRange_titles = {'lfsp':'slope param', 'lfip':'intercept param', 'fter':'face error param', 'ster':'scene error param', 'diff_at':'diffusion param'}
        x_ranges = [[1.5, 5], [-3.0, 3.0], [0.0, 0.3], [0.0, 0.3], [0.0, 0.9]]
        pRange_colors = ['deepskyblue','steelblue','orange','green','red'] # set colors so I know what is what
        pRange = mpe_model_dict['pRange']
        mDist = mpe_model_dict['mDist']
        plt.rcParams["figure.figsize"] = (15,3)
        fig_thetas, ax_thetas = plt.subplots(1,5)
        for ind, cur_key in enumerate(pRange_keys):
            ax_thetas[ind].set_xlim(x_ranges[ind][0],x_ranges[ind][1])
            ax_thetas[ind].set_yticklabels([])
            ax_thetas[ind].plot(pRange[cur_key], mDist[cur_key], color=pRange_colors[ind])
            ax_thetas[ind].set_title(pRange_titles[cur_key])
        plt.show()
        plt.savefig(os.path.join(model_dir,("sub-"+subj_opt+"_model-pSpP__thetas.png")))
        plt.close()

        # print out task prediction error to check model fit
        model_task_acc = sum(cur_df['task_performed_code'] == tE_belief.round())/len(tE_belief)
        print("model accurately predicted task performed ", round(100*model_task_acc), "'%' of trials")
        #print("task PE was ", sum(c_tE.round())/len(c_tE)) # round to see if miss (1), or hit (0)
    

# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - - - - Preprocess Data - - - - - - - - - - - - - - - - - - - - - - 
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
if args.preproc:
    # -- generate raw subjects list
    subjects = glob.glob(os.path.join(raw_bids,("sub-"+str(subj_opt)),"ses-0[1-2]","eeg","sub-*_ses-*_task-Quantum_eeg.bdf"))
    print(subjects)

    for raw_file in subjects:
        # pull out subject id number from raw file string
        sid = re.search("[0-9]{3,5}",raw_file)
        if sid:
            sub = sid.group(0)
        print("\ncurrently working on subject ", str(sub), "...")
        # pull out session number
        sid = re.search("ses-[0-2]{2}",raw_file)
        if sid:
            session_num = sid.group(0)
            session_num = int(session_num[-2:])
        print("\tsession ", str(session_num), "...\n")

        # -- load and add subject behavioral data (now contains model columns)
        beh_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv')) # load data frame with model results already added
        beh_df.to_csv(os.path.join(raw_behav,("sub-"+sub+"_metadata.csv"))) # save out as metadata so that we know what exactly we used
        
        # make a data frame with preproc parameters so we can save out a csv with details
        cur_csv = {'Participant_ID': sub, 'low_pass_filt': low_pass, 'high_pass_filt': high_pass, 'erp_baseline': epo_baseline, 'trl_baseline': 'None'}


        if not(os.path.exists( os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-preICA.fif")) )):
            # --------------------------------------------------------
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # 1) load raw data and set channel types and montage
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # --------------------------------------------------------
            raw = mne.io.read_raw_bdf(raw_file, preload = True)
            raw.set_channel_types({'EXG1':'emg', 'EXG2':'emg', 'EXG3':'eog', 'EXG4':'eog', 'EXG5':'eog', 'EXG6':'eog', 'EXG7':'ecg', 'EXG8':'emg'})
            raw.set_montage(montage = "biosemi64")
            events = mne.find_events(raw) # pull out the events (triggers) from the data file
            # reduce to just task events
            sampling_rate = raw.info['sfreq'] # get sampling rate
            start_save_trigs = events[(events[:,2] == 65737)] # find start of actual task data
            if int(sub) == 10162:
                task_start = (start_save_trigs[1,0]/sampling_rate) # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, tmax=((len(raw)/sampling_rate)-2/sampling_rate), include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 10106: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[2,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 10338: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[2,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 10700: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[1,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 10695: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[1,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 10083: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[1,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            elif int(sub) == 11033: # practice and task were collected in one file and so we need to delete practice
                task_start = (start_save_trigs[1,0]/sampling_rate) - 0.05 # convert sampling point for start of task to seconds
                raw.crop(tmin=task_start, include_tmax=True)
                events = mne.find_events(raw) # pull out the events (triggers) from the data file
            else:
                task_start = (start_save_trigs[0,0]/sampling_rate) # convert sampling point for start of task to seconds
            
            cur_csv['sampling_rate'] = sampling_rate
            cur_csv['ica_method'] = "input a copy of the continuous data with 1Hz highpass with no segment rejection THEN applied back to raw after selecting artefactual ICs"
            
            # --------------------------------------------------------
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # 2) Reference and then Filter data
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # --------------------------------------------------------
            # ----- reference ... Biosemi does not have an online reference, so we have to reference after loading the raw data
            print('\n\n - - - - - Referencing Data - - - - - -\n')
            eeg_filt_reref, _ = mne.set_eeg_reference(inst=raw, ref_channels='average') #['EXG1','EXG2']) 

            # ----- filtering 
            print('\n\n - - - - - Filtering Data - - - - - -\n')
            filt_picks = mne.pick_types(eeg_filt_reref.info, meg=False, eeg=True, eog=True, emg=True)
            eeg_filt_reref.filter(l_freq=high_pass, h_freq=low_pass, picks=filt_picks)
            
            # ----- draw a psd plot so we can make sure there is no weird freq. noise (e.g., line noise)
            print('\n\n - - - - - Plotting PSD - - - - - -\n')
            #eeg_filt_reref.compute_psd(fmin=0.01, fmax=65.0).plot() #.plot_psd(fmin=0.01, fmax=65.0)
            #mne.viz.plot_raw_psd(eeg_filt_reref, fmin=0.01, fmax=65.0)
            eeg_filt_reref.compute_psd(fmin=0.01, fmax=65.0, tmin=10, tmax=1000, picks='eeg').plot()
            #i = input("Press Enter to Continue if the power spectral density plots look OK: ")
            # -- Check for bridged electrodes
            print('\n\n - - - - - BRIDGED CHANNELS - - - - - -\n')
            bridged_chans, ed_mat = mne.preprocessing.compute_bridged_electrodes(eeg_filt_reref)
            print(bridged_chans)
            mne.viz.plot_bridged_electrodes(eeg_filt_reref.info, bridged_chans, ed_mat, title="Bridged Electrodes", topomap_args=dict(vlim=(None, 5)))
            #i = input("Press Enter to Continue if the bridged channels check look OK: ")
            

            # --------------------------------------------------------
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # 3) Annotate block breaks, inspect channels, reject bad channels, and interpolate
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # --------------------------------------------------------
            # ----- automatically mark breaks between blocks
            dur_list = []
            break_onsets = []
            descript_list = []
            start_blk_trigs = events[ (events[:,2] == 65737) ] # find starts of task blocks
            stop_blk_trigs = events[ (events[:,2] == 65536) ]  # find stop of previous block
            print(start_blk_trigs)
            print(stop_blk_trigs)
            for ind, cblkt in enumerate(stop_blk_trigs):
                cur_dur = (start_blk_trigs[(ind+1),0] - cblkt[0])/eeg_filt_reref.info['sfreq']
                dur_list.append(cur_dur + 3) # get time inbetween stop of one block and start of the next and add 2 seconds to this duration
                break_onsets.append(cblkt[0]/eeg_filt_reref.info['sfreq'] - 2.0) # add onset of block end to list and set start as half a second before the block end
                descript_list.append('bad_break')
            print('break_onsets: ', break_onsets, '\ndur_list: ', dur_list, '\ndescrpt_list: ', descript_list)
            block_annots = mne.Annotations(onset=break_onsets, duration=dur_list, description=descript_list, orig_time=eeg_filt_reref.info['meas_date'])
            eeg_filt_reref.set_annotations(block_annots)
            
            print('\n\n - - - - - Autodetecting bad channels (FASTER) - - - - - -\n')
            trig_inds = ( ( (np.asarray(events[:,2]) > 150) & (np.asarray(events[:,2]) < 200) ) | ( (np.asarray(events[:,2]) > 120) & (np.asarray(events[:,2]) < 130) ) ) # use cue and resp codes
            trig_events = events[trig_inds]
            print(len(trig_events))
            trig_epochs = mne.Epochs(raw = eeg_filt_reref, events = trig_events, tmin = -1.5, tmax = 2.5, reject=None,
                                    baseline = None, on_missing = 'warn', event_repeated = 'drop', preload = True)
            eeg_filt_reref.info['bads'] = find_bad_channels(trig_epochs, use_metrics=['variance','correlation','hurst','kurtosis'], thres=4.5, eeg_ref_corr=False)
            
            print('\n\n - - - - - Inspecting for bad channels and segments of data - - - - - -\n')
            # ----- plot the filtered data with events visible so we can inspect for bad channels and note if any artefacts seem to regularly happen around certain events
            eeg_filt_reref.plot(events=events, n_channels = 72, clipping=None, duration=40, scalings= {'eeg': 25e-6, 'emg': 30e-6, 'eog': 25e-6}, color={'eeg':'k', 'eog':'b', 'emg':'r', 'ecg':'m'}, block=True )
            i = input("Press Enter to Continue if you have finished selecting all bad channels and bad segments (if any): ")
            if eeg_filt_reref.info['bads']: 
                preICA_eeg = eeg_filt_reref.copy().interpolate_bads() # interpolate selected bad chans
                #preICA_eeg.plot(events=events, n_channels = 64, scalings= {'eeg': 20e-6, 'emg': 50e-6, 'eog': 35e-6}, block=True )
                cur_csv['bad_channels'] = ' '.join(eeg_filt_reref.info['bads'])
                #i = input("Press Enter to Continue if the interpolation plots look OK: ")
            else:
                preICA_eeg = eeg_filt_reref.copy()
                cur_csv['bad_channels'] = ""
            
            
            # ----- save out data at this point so if we want to change later parameters we can
            print(" \n\tsaving pre-ica data ...\n")
            preICA_eeg.save(fname = os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-preICA.fif")), overwrite=True)
            print(cur_csv)
            tmp_df = pd.DataFrame(cur_csv, index=[0])
            try:
                tmp_df.to_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")), index=False)
            except:
                print("someone else owns... skipping")
            # okay now break out of the subject loop so that the user has to run the code again for the next step
            break
            
        else:
            # ----- load preICA file
            raw_file = subjects[0] #raw_bids + f"sub-{sub}/ses-01/eeg/sub-{sub}_ses-01_task-Quantum_eeg.vhdr"
            preICA_eeg = mne.io.read_raw_fif(os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-preICA.fif")), preload = True)
            events = mne.find_events(preICA_eeg) # pull out the events (triggers) from the data file
            sampling_rate = preICA_eeg.info['sfreq'] # get sampling rate
            cur_csv = {'Participant_ID': sub, 'low_pass_filt': low_pass, 'high_pass_filt': high_pass, 'erp_baseline': str(epo_baseline), 'trl_baseline': 'None', 'sampling_rate': preICA_eeg.info['sfreq']}
            cur_csv['ica_method'] = "input a copy of the continuous data with 1Hz highpass with no segment rejection THEN applied back to raw after selecting artefactual ICs"
            tmp_df = pd.read_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")))
            try:
                cur_csv['bad_channels'] = ' '.join(list(tmp_df['bad_channels']))
            except:
                cur_csv['bad_channels'] = ''
            print(cur_csv)
            

        if not(os.path.exists( os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-1HzCopyVersion.fif")) )):
            # --------------------------------------------------------
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # 4A) run ICA on the data  ~  COPY METHOD
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # --------------------------------------------------------
            print('\n\n - - - - - Running ICA - - - - - -\n')
            # ----- now that we have removed bad channels and re-referenced, make a copy with a 1Hz high pass filter for ICA
            print('\nmaking a copy of the data and applying a ** 1 Hz ** high pass filter for ICA\n')
            eeg_copy = preICA_eeg.copy().filter(l_freq=1.0, h_freq=None)
            #i = input("Press Enter to Continue if the COPY of the eeg data with the 1Hz high pass filter looks OK: ")
            # ----- set up to run ICA on the copied data
            our_picks = mne.pick_types(eeg_copy.info, meg=False, eeg=True) #exclude=['EXG1', 'EXG2', 'EXG3', 'EXG4', 'EXG5', 'EXG6', 'EXG7', 'EXG8'])
            
            still_fitting = True
            while still_fitting:
                ICA_method = mne.preprocessing.ICA(method = 'infomax', max_iter=500, fit_params=dict(extended=True, max_iter=500))
                # ----- fit ICA
                print("\n - - fitting ICA to the COPY of the data\nstarted running ICA on the data at ", datetime.now().strftime('%I:%M:%S %p')," - - \n")
                ica_output = ICA_method.fit(eeg_copy, picks=our_picks, reject_by_annotation=True)
                ica_output.save(os.path.join(output_path,"ICA_1HzCopy",('sub-'+sub+'_ICA-1HzCopy_decomposition-ica.fif')), overwrite=True)
                print("\nfitting ICA to the COPY of the data\nfinished running ICA on the data at ", datetime.now().strftime('%I:%M:%S %p'),"\n")
                
                # - - - - start code from Xitong - - - - 
                # ----- ICLabel: identify occular artifacts
                ic_labels = label_components(eeg_copy, ica_output, method="iclabel")
                # extract the outputs from the iclabels
                labels = ic_labels["labels"]
                probas = ic_labels['y_pred_proba']
                ica_labels_probs = [{"component": idx, "label": label, "probability": proba} for idx, (label, proba) in
                                    enumerate(zip(ic_labels["labels"], ic_labels['y_pred_proba']))]
                # using a conservative threshold. when probablity is larger than 90%. https://eeglab.org/tutorials/11_Scripting/automated_pipeline.html
                exclude_idx = [idx for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9] 
                exclude_label = [label for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9]
                exclude_prob = [proba for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9]
                ica_exclusion_info = []
                # print out the ica component to be excluded
                for i, label, prob in zip(exclude_idx, exclude_label, exclude_prob):
                    ica_exclusion_info.append({
                        "component_index": i,
                        "label": label,
                        "probability": float(prob)
                        })
                    print(f"Excluding these ICA components: {i} {label} {float(prob)}")
                # exclude the ic components identified as artifacts above
                ica_output.exclude = exclude_idx
                # - - - - end code from Xitong - - - - 
                
                # ----- plot first 60 topoplots for a quick view of what components might be artifacts
                figA=ica_output.plot_components(picks=range(20))
                figA.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-1HzCopy_components_0-19.png')),dpi=500,bbox_inches="tight")
                figB=ica_output.plot_components(picks=range(20,40))
                figB.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-1HzCopy_components_20-39.png')),dpi=500,bbox_inches="tight")
                figC=ica_output.plot_components(picks=range(40,min(60,ica_output.n_components_)))
                figC.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-1HzCopy_components_40-59.png')),dpi=500,bbox_inches="tight")
                # ----- manually inspect and select artifactual ICs
                mne.viz.plot_ica_sources(ica_output, picks=range(0, min(60, ica_output.n_components_)), inst=preICA_eeg, block=True)
                print(ica_output.exclude)
                print('The ICs marked for rejection are: ' + str(ica_output.exclude))
                i1 = input('Are you ready to move on to double checking the bad IC selection? [y/n]: ')
                if i1 == 'y':
                    still_fitting = False
                elif i1 == 'n':
                    print("fitting ICA again to try to get a better decomposition")
            
            still_selecting = True
            while still_selecting:
                mne.viz.plot_ica_overlay(ica_output, inst=preICA_eeg, start=0, stop=15000, title='Signal before (in red) and after (in black) rejecting selected ICs', show=True)
                print('The ICs marked for rejection are: ' + str(ica_output.exclude))
                i2 = input('Are you sure you want to proceed? [y/n]: ' )
                if i2 == 'y':
                    cur_csv['1HzCopy_bad_ICs'] = str(ica_output.exclude)
                    still_selecting = False
                else:
                    print("\nPlotting components again so that ICs marked for rejection can be changed...")
                    ica_output.plot_components() # here is where we actually mark for rejection
            # ----- save out visual of plots
            try:
                figD=ica_output.plot_components(picks=ica_output.exclude)
                figD.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-1HzCopy_components_rejected.png')),dpi=500,bbox_inches="tight")
            except:
                print("no rejected ICs... no png saved")
            # ----- apply ICA back to original data
            ica_output.apply(preICA_eeg) 
            postICA_eeg_v1 = preICA_eeg.copy()
            postICA_eeg_v1.plot(events=events,  n_channels = 72, clipping=None, duration=20, scalings= {'eeg': 20e-6, 'emg': 30e-6, 'eog': 20e-6}, color={'eeg':'k', 'eog':'b', 'emg':'r', 'ecg':'m'}, block=True )
            i = input("Press Enter to Continue if the post-ica data looks OK: ")
            # ----- save out data at this point so if we want to change later parameters we can
            print(" \n\tsaving post-ica data ...\n")
            postICA_eeg_v1.save(fname = os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-1HzCopyVersion.fif")), overwrite=True)
            print(cur_csv)
            cur_df = pd.DataFrame(cur_csv, index=[0])
            try:
                cur_df.to_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")), index=False)
            except:
                print("someone else owns... skipping")
        else:
            # ----- load postICA file
            postICA_eeg_v1 = mne.io.read_raw_fif(os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-1HzCopyVersion.fif")), preload = True)
            events = mne.find_events(postICA_eeg_v1) # pull out the events (triggers) from the data file
            sampling_rate = postICA_eeg_v1.info['sfreq'] # get sampling rate
            cur_csv = {'Participant_ID': sub, 'low_pass_filt': low_pass, 'high_pass_filt': high_pass, 'erp_baseline': str(epo_baseline), 'trl_baseline': 'None', 'sampling_rate': postICA_eeg_v1.info['sfreq']}
            cur_csv['ica_method'] = "input a copy of the continuous data with 1Hz highpass with no segment rejection THEN applied back to raw after selecting artefactual ICs"
            tmp_df = pd.read_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")))
            try:
                cur_csv['bad_channels'] = ' '.join(list(tmp_df['bad_channels']))
            except:
                cur_csv['bad_channels'] = ''
            #cur_csv['1HzCopy_bad_ICs'] = tmp_df['1HzCopy_bad_ICs'].to_list()
            print(cur_csv)
            
        if not(os.path.exists( os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-OrigDataVersion.fif")) )):
            # --------------------------------------------------------
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # 4B) run ICA on the data  ~  ORIGINAL DATA METHOD
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
            # --------------------------------------------------------
            preICA_eeg = mne.io.read_raw_fif(os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-preICA.fif")), preload = True) # load preICA file back in again
            print('\n\n - - - - - Running ICA - - - - - -\n')
            # ----- set up to run ICA on the ORIGINAL data
            our_picks = mne.pick_types(preICA_eeg.info, meg=False, eeg=True) #exclude=['EXG1', 'EXG2', 'EXG3', 'EXG4', 'EXG5', 'EXG6', 'EXG7', 'EXG8'])
            
            still_fitting = True
            while still_fitting:
                ICA_method = mne.preprocessing.ICA(method = 'infomax', max_iter=500, fit_params=dict(extended=True, max_iter=500), random_state=np.random.randint(1,4294967296))
                # ----- fit ICA
                print("\n - - fitting ICA to the ORIGINAL data\nstarted running ICA on the data at ", datetime.now().strftime('%I:%M:%S %p')," - - \n")
                ica_output = ICA_method.fit(preICA_eeg, picks=our_picks, reject_by_annotation=True, reject=pre_ica_reject_dict)
                ica_output.save(os.path.join(output_path,"ICA_OrigData",('sub-'+sub+'_ICA-OrigData_decomposition-ica.fif')), overwrite=True)
                print("\nfitting ICA to the ORIGINAL data\nfinished running ICA on the data at ", datetime.now().strftime('%I:%M:%S %p'),"\n")
                
                # - - - - start code from Xitong - - - - 
                # ----- ICLabel: identify occular artifacts
                ic_labels = label_components(preICA_eeg, ica_output, method="iclabel")
                # extract the outputs from the iclabels
                labels = ic_labels["labels"]
                probas = ic_labels['y_pred_proba']
                ica_labels_probs = [{"component": idx, "label": label, "probability": proba} for idx, (label, proba) in
                                    enumerate(zip(ic_labels["labels"], ic_labels['y_pred_proba']))]
                # using a conservative threshold. when probablity is larger than 90%. https://eeglab.org/tutorials/11_Scripting/automated_pipeline.html
                exclude_idx = [idx for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9] 
                exclude_label = [label for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9]
                exclude_prob = [proba for idx, (label, proba) in enumerate(zip(labels, probas)) if 
                                label not in ["brain", "other"] and proba > 0.9]
                ica_exclusion_info = []
                # print out the ica component to be excluded
                for i, label, prob in zip(exclude_idx, exclude_label, exclude_prob):
                    ica_exclusion_info.append({
                        "component_index": i,
                        "label": label,
                        "probability": float(prob)
                        })
                    print(f"Excluding these ICA components: {i} {label} {float(prob)}")
                # exclude the ic components identified as artifacts above
                ica_output.exclude = exclude_idx
                # - - - - end code from Xitong - - - - 
                
                # ----- plot first 60 topoplots for a quick view of what components might be artifacts
                figA=ica_output.plot_components(picks=range(20))
                figA.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-OrigData_components_0-19.png')),dpi=500,bbox_inches="tight")
                figB=ica_output.plot_components(picks=range(20,40))
                figB.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-OrigData_components_20-39.png')),dpi=500,bbox_inches="tight")
                figC=ica_output.plot_components(picks=range(40,min(60,ica_output.n_components_)))
                figC.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-OrigData_components_40-59.png')),dpi=500,bbox_inches="tight")
                # ----- manually inspect and select artifactual ICs
                mne.viz.plot_ica_sources(ica_output, picks=range(0, min(60, ica_output.n_components_)), inst=preICA_eeg, block=True)
                print(ica_output.exclude)
                print('The ICs marked for rejection are: ' + str(ica_output.exclude))
                i1 = input('Are you ready to move on to double checking that the bad IC selection was saved? [y/r]: ')
                if i1 == 'y':
                    still_fitting = False
                elif i1 == 'r':
                    print("fitting ICA again to try to get a better decomposition")
                
            still_selecting = True
            while still_selecting:
                mne.viz.plot_ica_overlay(ica_output, inst=preICA_eeg, start=0, stop=15000, title='Signal before (in red) and after (in black) rejecting selected ICs')
                print('The ICs marked for rejection are: ' + str(ica_output.exclude))
                i2 = input('Are you sure you want to proceed? [y/n]: ' )
                if i2 == 'y':
                    cur_csv['OrigData_bad_ICs'] = str(ica_output.exclude)
                    still_selecting = False
                elif i2 == 'n':
                    print("\nPlotting components again so that ICs marked for rejection can be changed...")
                    ica_output.plot_components() # here is where we actually mark for rejection
            # try to save out visual of plots
            try:
                figD=ica_output.plot_components(picks=ica_output.exclude)
                figD.savefig(os.path.join(output_path,"ICA_screenshots",('sub-'+sub+'_ICA-OrigData_components_rejected.png')),dpi=500,bbox_inches="tight")
            except:
                print("no rejected ICs... no png saved")
            # ----- apply ICA back to original data
            ica_output.apply(preICA_eeg) 
            postICA_eeg_v2 = preICA_eeg.copy()
            postICA_eeg_v2.plot(events=events, n_channels = 72, clipping=None, duration=20, scalings= {'eeg': 20e-6, 'emg': 30e-6, 'eog': 20e-6}, color={'eeg':'k', 'eog':'b', 'emg':'r', 'ecg':'m'}, block=True )
            i = input("Press Enter to Continue if the post-ica data looks OK: ")
            # ----- save out data at this point so if we want to change later parameters we can
            print(" \n\tsaving post-ica data ...\n")
            postICA_eeg_v2.save(fname = os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-OrigDataVersion.fif")), overwrite=True)
            print(cur_csv)
            cur_df = pd.DataFrame(cur_csv, index=[0])
            try:
                cur_df.to_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")), index=False)
            except:
                print("someone else owns... skipping")
            # okay now break out of the subject loop so that the user has to run the code again for the next step
            break
            
        else:
            # ----- load postICA file
            postICA_eeg_v1 = mne.io.read_raw_fif(os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-1HzCopyVersion.fif")), preload = True)
            postICA_eeg_v2 = mne.io.read_raw_fif(os.path.join(output_path,("sub-"+sub+"_task-Quantum_eeg-postICA-OrigDataVersion.fif")), preload = True)
            # two subjs were missed before and need to be cropped
            if int(sub)==10697:
                # one extra trial at stat
                postICA_eeg_v1.crop(tmin=100)
                postICA_eeg_v2.crop(tmin=100)
            if int(sub)==10695:
                # one extra trial at stat
                postICA_eeg_v1.crop(tmin=278)
                postICA_eeg_v2.crop(tmin=278)
            events = mne.find_events(postICA_eeg_v1) # pull out the events (triggers) from the data file
            sampling_rate = postICA_eeg_v1.info['sfreq'] # get sampling rate
            cur_csv = {'Participant_ID': sub, 'low_pass_filt': low_pass, 'high_pass_filt': high_pass, 'erp_baseline': str(epo_baseline), 'trl_baseline': 'None', 'sampling_rate': postICA_eeg_v1.info['sfreq']}
            cur_csv['ica_method'] = "input a copy of the continuous data with 1Hz highpass with no segment rejection THEN applied back to raw after selecting artefactual ICs"
            tmp_df = pd.read_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")))
            try:
                cur_csv['bad_channels'] = ' '.join(list(tmp_df['bad_channels']))
            except:
                cur_csv['bad_channels'] = ''
            #cur_csv['OrigData_bad_ICs'] = tmp_df['OrigData_bad_ICs'].to_list()
            #cur_csv['1HzCopy_bad_ICs'] = tmp_df['1HzCopy_bad_ICs'].to_list()
            print(cur_csv)
        
        # --------------------------------------------------------
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        # 5) re-reference data
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        # --------------------------------------------------------
        #print('\n\n - - - - - Re-referencing Data - - - - - -\n')
        # now that data have been cleaned with ICA, re-reference to the average of all electrodes before epoching
        postICA_eeg_v1, _ = mne.set_eeg_reference(inst=postICA_eeg_v1, ref_channels='average') #['EXG1','EXG2']) #'average'
        postICA_eeg_v2, _ = mne.set_eeg_reference(inst=postICA_eeg_v2, ref_channels='average') #['EXG1','EXG2']) #'average'
        
        # --------------------------------------------------------
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        # 6) epoch data
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        # --------------------------------------------------------
        # cue onset    ...  0 ms
        # delay onset  ...  1000 ms
        # stim onset   ...  1500 ms
        # feed onset   ...  resp onset (variable) ... duration 1250 ms
        # ITI duration: 2000 ms - 3000 ms
        # - - get events from the data file
        #        1) cue onset
        #        2) stimulus onset
        #        3) response/fixation onset (feedback happens right after resp is made)
        print('\n\n - - - - - Epoching Data - - - - - -\n')
        # get events (triggers) related to the cue/state
        cue_events = events[( (np.asarray(events[:,2]) > 150) & (np.asarray(events[:,2]) < 190) )]
        print("total of ", len(cue_events), " cue events found\n")
        # get events (triggers) related to the stimulus (face/scene)
        stim_events = events[( (((np.asarray(events[:,2]) == 117) | (np.asarray(events[:,2]) == 119)) | ((np.asarray(events[:,2]) == 137) | (np.asarray(events[:,2]) == 139))) | ((np.asarray(events[:,2]) > 216) & (np.asarray(events[:,2]) < 240)) )]
        print("total of ", len(stim_events), " stim events found\n")
        # get events (triggers) related to the response and feedback onset
        resp_events = events[( ((np.asarray(events[:,2]) > 120) & (np.asarray(events[:,2]) < 130) | (np.asarray(events[:,2]) == 109)) )]
        print("total of ", len(resp_events), " resp events found\n")
        
        print(cur_csv)
        cur_df = pd.DataFrame(cur_csv, index=[0])
        try:
            cur_df.to_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters.csv")), index=False)
        except:
            print("someone else owns the output... saving with 2 added to end")
            cur_df.to_csv(os.path.join(output_path,("sub-"+sub+"_task-Quantum_preprocessingParameters2.csv")), index=False)
        try:
            num_interp_already = len(str(cur_csv['bad_channels']).split(' '))
        except:
            num_interp_already = 0
        
        eeg_reref_dict = {'1HzCopy':postICA_eeg_v1, 'OrigData':postICA_eeg_v2} # eeg_reref_dict = {'1HzCopy':eeg_reref_v1, 'OrigData':eeg_reref_v2}
        for dkey in ['OrigData']: #'1HzCopy',
            eeg_reref = eeg_reref_dict[dkey]
            
            # ----- epoch trl epochs further into their specific events
            cue_epochs = mne.Epochs(raw = eeg_reref, events = cue_events, event_id = cue_codes, tmin = -1, tmax = 3, reject=None,
                                    baseline = None, on_missing = 'warn', event_repeated = 'drop', metadata = beh_df, preload = True) # used to use reject=epo_reject_dict
            
            stim_epochs = mne.Epochs(raw = eeg_reref, events = stim_events, event_id = stim_codes, tmin = -1, tmax = 3, reject=None,
                                    baseline = None, on_missing = 'warn', event_repeated = 'drop', metadata = beh_df, preload = True)
            
            resp_epochs = mne.Epochs(raw = eeg_reref, events = resp_events, event_id = resp_codes, tmin = -1, tmax = 3, reject=None,
                                    baseline = None, on_missing = 'warn', event_repeated = 'drop', metadata = beh_df, preload = True)
                
            # modify entries in trig dict to be more informative during preprocessing (aka change numeric codes to strings)
            copy_of_events = mne.find_events(eeg_reref)
            mod_copy_of_events = mne.event.shift_time_events(copy_of_events, np.asarray([103,107]), tshift = -1.25, sfreq = sampling_rate)
            feed_inds = ( (np.asarray(mod_copy_of_events[:,2]) > 100) & (np.asarray(mod_copy_of_events[:,2]) < 108) )
            feed_events = mod_copy_of_events[feed_inds]
            print("feedback events: ", feed_events)
            feed_epochs = mne.Epochs(raw = eeg_reref, events = feed_events, event_id = feedback_codes, tmin = -1, tmax = 3, reject=None,
                                        baseline = None, on_missing = 'warn', event_repeated = 'drop', metadata = beh_df, preload = True)
            
            # ----- auto remove bad channels at the epoch level and then manually inspect/reject bad epochs
            # create dict of epochs to inspect
            epo_dict = { 'cue':cue_epochs, 'stim':stim_epochs, 'resp':resp_epochs, 'feed':feed_epochs}
            epo_ar_dict = { 'cue':{}, 'stim':{}, 'resp':{}, 'feed':{}}
            
            epochs_currently_wanted = ['cue','feed'] # 'cue','stim','resp','feed'
            for cur_epo in epochs_currently_wanted:
                cur_epo_obj = epo_dict[cur_epo] # pull out current epoch object
                epo_picks = mne.pick_types(cur_epo_obj.info, meg=False, eeg=True) # get channels
                
                # # ---- drop bad epochs
                if int(sub)==10513:
                    cur_epo_obj.info['bads'] = ['P2']
                    cur_epo_obj.interpolate_bads() # INTERPOLATE
                    ar = AutoReject(n_interpolate=[5], random_state=11, n_jobs=8, verbose=True) # we are manually interpolating P2 for this subject so have to reduce by 1
                else:
                    ar = AutoReject(n_interpolate=[6], random_state=11, n_jobs=8, verbose=True)
                
                # -- fit autoreject and get reject log 
                ar.fit(cur_epo_obj)
                epochs_ar, reject_log = ar.transform(cur_epo_obj, return_log=True)
                epo_ar_dict[cur_epo]['reject_log'] = reject_log
                print(f'\nNumber of {cur_epo} epochs originally: {cur_epo_obj._data.shape[0]}, ' f'after autoreject: {epochs_ar._data.shape[0]}\n')
                
                # -- save out bad epochs in a separate epoch object and just apply interpolation
                epo_ar_dict[cur_epo]['bad_epochs'] = reject_log.bad_epochs.copy()
                reject_log.bad_epochs[:] = False
                epo_ar_dict[cur_epo]['epochs_ar'] = ar.transform(cur_epo_obj, reject_log=reject_log) # transform again without dropping bad epochs this time
            
            for cur_epo in epochs_currently_wanted:  
                rej_epo = True
                while rej_epo:
                    epochs_ar = epo_ar_dict[cur_epo]['epochs_ar']
                    reject_log = epo_ar_dict[cur_epo]['reject_log']
                    bad_epochs = epo_ar_dict[cur_epo]['bad_epochs']
                    
                    # -- plot reject log for visualization
                    reject_log.plot('horizontal')
                    
                    # -- plot bad epochs
                    #mne.viz.plot_epochs(epochs_ar[bad_epochs], picks='all', events=events, n_channels = 72, n_epochs=6, scalings= {'eeg': 20e-6, 'emg': 30e-6, 'eog': 20e-6}, block=True )
                    
                    # -- plot with just interpolation and bad manual selection from above for full manual inspection
                    mne.viz.plot_epochs(epochs_ar, picks='all', events=events, n_channels = 72, n_epochs=6, scalings= {'eeg': 20e-6, 'emg': 30e-6, 'eog': 20e-6}, block=True )
                    
                    #epo_events = mne.find_events(cur_epo_obj)
                    #mne.viz.plot_epochs(cur_epo_obj, picks='all', events=events, n_channels = 72, n_epochs=6, scalings= {'eeg': 20e-6, 'emg': 30e-6, 'eog': 20e-6}, block=True )
                    
                    ie = input('\nAre you sure you want to proceed? [y/n]: ')
                    if ie == 'y':
                        rej_epo = False
                
                epochs_ar.save(os.path.join(output_path, ("ICA_"+dkey), ("sub-"+sub+"_task-Quantum_"+cur_epo+"_eeg-epo.fif")), overwrite=True)
                epochs_ar.drop_bad()

                print("Remaining number of usable epochs for ~", cur_epo, "~ time-locked was ", epochs_ar._data.shape[0])
                i = input("Press enter to continue once you've added the usable number of epochs to the google sheet: ")







# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - - Generate Basic ERP Plots - - - - - - - - - - - - - - - - - - -
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
"""
Common ERPs
  P2: centro-frontal & parieto-occipital, 150-200ms
       larger = increased vigilance, attention
  N2: ?, 200-350ms
       larger = more cogntiive control, response inhibition, conflict
  P3a: fronto-central, F3/4, 300-600ms
       decision-making, attention, and novelty processing
  P3b: centro-parietal, P3/4, 300-600ms
       cognitive processing, memory storage, and context updating
  LPC: late positive component 400-800ms
       restructuring of information
"""
if os.path.exists('/data/backed_up'):
    output_path = '/data/backed_up/shared/TRIIMS/eeg/' # '/data/backed_up/shared/TRIIMS/eeg/'
else:
    output_path = '/Shared/lss_kahwang_hpc/data/TRIIMS/eeg/'
if args.gen_vis_erp_plots:
    subjs_to_exclude = ["10338", "10377", "10381", "10383", "10385", "10387", "10389", "10391", "10392", "10514", 
                        "10524", "10528", "10586", "10694", "10698", "10700", "10703", "10852", "10853", "10855"] # , "10691", "10693", "10695", "10847", "10856", "11020", "11058"
    
    # # FEEDBACK
    # # -- get list of epoched subjects
    # epo_subjects = glob.glob(os.path.join(output_path, "ICA_1HzCopy", ("sub-*_task-Quantum_feed_eeg-epo.fif")))
    # sub_list = []
    # for epo_file in epo_subjects:
    #     # pull out subject id number from raw file string
    #     sid = re.search("[0-9]{5}",epo_file)
    #     if sid:
    #         if sid.group(0) not in subjs_to_exclude:
    #             sub_list.append(sid.group(0))
    
    # for sub in sub_list:
    #     print("\ncurrently working on subject ", str(sub), "...")

    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     # 1) load raw data and set channel types and montage
    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     #epo_eeg = mne.read_epochs(os.path.join(output_path,("sub-"+sub+"_task-Quantum_stim_"+ica_version+"_eeg-epo.fif")), preload = False)
    #     epo_eeg = mne.read_epochs(os.path.join(output_path, "ICA_1HzCopy", ("sub-"+sub+"_task-Quantum_feed_eeg-epo.fif")), preload = True)
    #     epo_meta = epo_eeg.metadata
    #     epo_meta['sE'] = epo_eeg.metadata['pSpP_sE'].round(1)
    #     epo_meta['tE'] = epo_eeg.metadata['pSpP_tE'].round(1)
    #     epo_meta['entropy'] = epo_eeg.metadata['pSpP_entropy'].round(1)
    #     # --  apply baseline
    #     epo_eeg.apply_baseline((-.25, .15))

    #     print(epo_meta.groupby(['sE'])['correct'].count().reset_index())
    #     print(epo_meta.groupby(['tE'])['correct'].count().reset_index())
    #     print(epo_meta.groupby(['entropy'])['correct'].count().reset_index())
        
    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     # 2) convert epoched file to a pandas dataframe format
    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     epo_df = epo_eeg.to_data_frame() # time will be in milliseconds and channel measurements in microvolts now
        
    #     sE = epo_eeg.metadata['pSpP_sE'].round(1)
    #     tE = epo_eeg.metadata['pSpP_tE'].round(1)
    #     cE = epo_eeg.metadata['pSpP_cE'].round(1)
    #     entropy = epo_eeg.metadata['pSpP_entropy'].round(1)
    #     epo_df_sE = []
    #     epo_df_tE = []
    #     epo_df_cE = []
    #     epo_df_entropy = []
    #     epo_df_sPE = []
    #     epo_df_tPE = []
    #     for epo_num in range(int(epo_df["epoch"].max()+1)):
    #         for tp in range(len(epo_df.loc[epo_df["epoch"]==epo_num])):
    #             epo_df_sE.append(sE[epo_num])
    #             epo_df_tE.append(tE[epo_num])
    #             epo_df_cE.append(cE[epo_num])
    #             epo_df_entropy.append(entropy[epo_num])
    #             epo_df_sPE.append(np.abs((1-sE[epo_num]) - epo_eeg.metadata['tState'][epo_num]))
    #             epo_df_tPE.append(np.abs((1-tE[epo_num]) - epo_eeg.metadata['tTask'][epo_num]))
    #     epo_df["sE"] = epo_df_sE
    #     epo_df["tE"] = epo_df_tE
    #     epo_df["cE"] = epo_df_cE
    #     epo_df["entropy"] = epo_df_entropy
    #     epo_df["sPE"] = epo_df_sPE
    #     epo_df["tPE"] = epo_df_tPE
        
    #     epo_df["sE_bin"] = np.where(np.asarray(epo_df_sE)<.1, 1, np.where(np.asarray(epo_df_sE)<.9, 2, 3))
    #     epo_df["tE_bin"] = np.where(np.asarray(epo_df_tE)<.1, 1, np.where(np.asarray(epo_df_tE)<.9, 2, 3))
    #     epo_df["cE_bin"] = np.where(np.asarray(epo_df_cE)<.1, 1, np.where(np.asarray(epo_df_cE)<.9, 2, 3))
    #     epo_df["entropy_bin"] = np.where(np.asarray(epo_df_entropy)<.1, 1, np.where(np.asarray(epo_df_entropy)<.55, 2, 3))
    #     epo_df["sPE_bin"] = np.where(np.asarray(epo_df_sPE)<.2, 1, np.where(np.asarray(epo_df_sPE)<.8, 2, 3))
    #     epo_df["tPE_bin"] = np.where(np.asarray(epo_df_tPE)<.4, 1, np.where(np.asarray(epo_df_tPE)<.6, 2, 3))
        
    #     # -- grab occipital channels since it is a visual erp
    #     #channels = ["O1","Oz","O2"] # use occipital channels for primary visual erps
    #     #channels = ["P3","P5","P7","PO3","PO7","O1","O2","PO4","PO8","P8","P6","P4"]
    #     #channels = ["O2","PO4","PO8","P8","P6","P4"]
    #     #channels = ["FCz","FC1","FC2","Cz","C1","C2"]
    #     channels = ["CPz", "CP1", "CP2", "Pz", "P1", "P2"]
    #     #epo_df["O1_Oz_O2"] = epo_df[channels].nanmean()
        
    #     # -- print dataframe so we can see what it looks like
    #     print(epo_df.iloc[:5,:10]) # print a subset of the df
    #     # create data frame with just time points, target conditions, epochs, and occipital electrode average
    #     vis_erp_data = pd.melt(epo_df[(["sPE_bin","tPE_bin","entropy_bin","time","condition","epoch"]+channels)], id_vars=["sPE_bin","tPE_bin","entropy_bin","time","condition","epoch"], value_vars=channels)
    #     print(vis_erp_data)

    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     # 3) generate basic visual erp plots of the data
    #     # - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #     sub_epo_times = vis_erp_data[((vis_erp_data.time>-.250) & (vis_erp_data.time<1.000))]
    #     # -- actually generate and display the erp plot
    #     fig = plt.figure() # might not need this...
    #     sns.lineplot(x='time', y='value', hue='sPE_bin', data=sub_epo_times[sub_epo_times.condition=="incorrect"])
    #     fig.suptitle("correct or incorrect")
    #     plt.draw()
    #     i = input("Press Enter to Continue: ")
        
    #     fig = plt.figure() # might not need this...
    #     sns.lineplot(x='time', y='value', hue='tPE_bin', data=sub_epo_times[sub_epo_times.condition=="incorrect"])
    #     fig.suptitle("correct or incorrect")
    #     plt.draw()
    #     i = input("Press Enter to Continue: ")
        
    #     # # fig = plt.figure() # might not need this...
    #     # # sns.lineplot(x='time', y='value', hue='cE', data=sub_epo_times[sub_epo_times.condition=="incorrect"])
    #     # # fig.suptitle("correct or incorrect")
    #     # # plt.draw()
    #     # # i = input("Press Enter to Continue: ")
        
    #     fig = plt.figure() # might not need this...
    #     sns.lineplot(x='time', y='value', hue='entropy_bin', data=sub_epo_times[sub_epo_times.condition=="incorrect"])
    #     fig.suptitle("correct or incorrect")
    #     plt.draw()
    #     i = input("Press Enter to Continue: ")
        
    #     fig = plt.figure() # might not need this...
    #     sns.lineplot(x='time', y='value', hue='condition', data=sub_epo_times)
    #     fig.suptitle("correct or incorrect")
    #     plt.draw()
    #     i = input("Press Enter to Continue: ")


    # ---- GROUP TEST
    subid_list = ["10083","10376","10382","10384","10511",
                  "10513","10517","10518","11019","11020",
                  "11023","11024","11036","11037","11039",
                  "11051","11053","11054","11063"]
    
    # for P3a: 300-600ms after novel stimulus ... 
    #channels = ["F3", "F4"]
    # for P3b: 300-600ms after novel stimulus ...
    #channels = ["P3", "P4"]
    
    for dkey in ['1HzCopy']: # ,'OrigData']:
        # make output directory if it doesn't already exist
        if not( os.path.exists(os.path.join(output_path,'ERPs',dkey)) ):
            os.mkdir( os.path.join(output_path,'ERPs',dkey) )

        for epoch in ['cue']: # ['cue', 'stim', 'feed', 'resp']:
            grand_list1 = []
            grand_list2 = []
            grand_list3 = []
            grand_list4 = []
            for sidx, sub in enumerate(subid_list):
                # -- load full dataframe with trial-level info
                cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                # add state derivative
                sE = np.asarray(cur_df['pSpP_sE'])
                cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                sE_c = sE - 0.5
                switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                sE_switch = np.zeros(len(cur_df))
                sE_switch[switch_indices] = 1
                cur_df['pSpP_sE_switch'] = sE_switch
                cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next']]
                
                # -- load epoch file
                epo_eeg = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{sub}_task-Quantum_{epoch}_eeg-epo.fif"))
                epo_eeg.info['bads']=[] # make sure no channels are marked as bad
                epo_eeg.drop_bad() # MAYBE DELETE ???
                epo_meta = epo_eeg.metadata
                epo_meta = pd.merge(epo_meta, cur_df, on=['subject','block','trial'], how='left')
                epo_eeg.metadata = epo_meta
                
                # --  apply baseline
                epo_eeg.apply_baseline((-.75, -.10))
                
                # -- Query metadata to create ERPs (Evoked objects)
                #channels = ["F3", "F4"] # channels for ERP ... P3a
                channels = ["F3"] # ["FCz", "FC1", "FC2", "Fz", "F1", "F2", "Cz", "C1", "C2"] # channels for ERP ... P3a
                evoked_context_switch = epo_eeg["pSpP_sE_switch_prev == 1"].average() # "prev_state_switch == 1"
                evoked_context_repeat = epo_eeg["pSpP_sE_switch_prev == 0"].average() # "prev_state_switch == 0"
                # mne.viz.plot_compare_evokeds(
                #                                 {'Context Switch': evoked_context_switch, 'Context Repeat': evoked_context_repeat},
                #                                 picks=channels, title=f"{epoch} time-locked ({dkey}) channels: {channels}"
                #                             )
                grand_list1.append(evoked_context_switch)
                grand_list2.append(evoked_context_repeat)
                
                # channels = ["P3", "P4"] # channels for ERP ... P3b
                channels = ["P3"] # ["Cz", "C1", "C2", "Pz", "P1", "P2", "POz", "PO3", "PO4"] # channels for ERP ... P3b
                evoked_context_switch = epo_eeg["pSpP_sE_switch_prev == 1"].average() # "prev_state_switch == 1"
                evoked_context_repeat = epo_eeg["pSpP_sE_switch_prev == 0"].average() # "prev_state_switch == 0"
                # mne.viz.plot_compare_evokeds(
                #                                 {'Context Switch': evoked_context_switch, 'Context Repeat': evoked_context_repeat},
                #                                 picks=channels, title=f"{epoch} time-locked ({dkey}) channels: {channels}"
                #                             )
                # i = input("Press Enter to Continue: ")
                grand_list3.append(evoked_context_switch)
                grand_list4.append(evoked_context_repeat)
                
            grand_average1 = mne.grand_average(grand_list1)
            grand_average2 = mne.grand_average(grand_list2)
            channels = ["F3"] # ["FCz", "FC1", "FC2", "Fz", "F1", "F2", "Cz", "C1", "C2"] # channels for ERP ... P3a
            fig1 = mne.viz.plot_compare_evokeds(
                                                    {'Context Switch': grand_average1, 'Context Repeat': grand_average2},
                                                    picks=channels, title=f"{epoch} time-locked ({dkey}) channels: {channels}"
                                                )
            
            grand_average3 = mne.grand_average(grand_list3)
            grand_average4 = mne.grand_average(grand_list4)
            channels = ["P3"] # ["Cz", "C1", "C2", "Pz", "P1", "P2", "POz", "PO3", "PO4"] # channels for ERP ... P3b
            fig2 = mne.viz.plot_compare_evokeds(
                                                    {'Context Switch': grand_average3, 'Context Repeat': grand_average4},
                                                    picks=channels, title=f"{epoch} time-locked ({dkey}) channels: {channels}"
                                                )
            
            # 2. Add vertical shading (e.g., between 100 ms and 200 ms)
            # Note: MNE's plot_compare_evokeds returns a list of figures
            highlight=[(.080, .130), (.200, .400), (.300, .600)] # P1, N2
            for cfig in [fig1, fig2]:
                for fig in cfig:
                    for ax in fig.get_axes():
                        for hl in highlight:
                            # Add shading with axvspan (using seconds for the time unit)
                            ax.axvspan(hl[0], hl[1], color='gray', alpha=0.15, label='Time Window')
            
            i = input("Press Enter to Continue: ")





# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - -    Run Time Frequency     - - - - - - - - - - - - - - - - - - -
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
from decoding_functions import run_full_TFR_classification, run_dim_prediction, matrix_permutation, decoding_prediction_parallel, searchlight_prediction_parallel, decoding_JPprediction_parallel , searchlight_JPprediction_parallel
if os.path.exists('/data/backed_up'):
    output_path = '/data/backed_up/shared/TRIIMS/eeg/' # '/data/backed_up/shared/TRIIMS/eeg/'
else:
    output_path = '/Shared/lss_kahwang_hpc/data/TRIIMS/eeg/'
n_jobs = 8

def mirror_evoke(ep):
	
	e = ep.copy()
	nd = np.concatenate((np.flip(e._data[:,:,e.time_as_index(-1)[0]:e.time_as_index(0)[0]], axis=2), e._data, np.flip(e._data[:,:,e.time_as_index(e.tmax-1)[0]:e.time_as_index(e.tmax)[0]],axis=2)),axis=2)
	tnmin = e.tmin - 1
	tnmax = e.tmax + 1 
	e._set_times(np.arange(tnmin,tnmax+e.times[2]-e.times[1],e.times[2]-e.times[1]))
	e._data = nd

	return e

def run_TFR(sub, epoch):
    ''' run frequency decomp and save, sub by sub'''
    for dkey in ['1HzCopy','OrigData']:
        epch = mne.read_epochs(os.path.join(output_path, 'preproc', ("ICA_"+dkey), ("sub-"+sub+"_task-Quantum_"+epoch+"_eeg-epo.fif")))
        epch.info['bads']=[] # make sure no channels are marked as bad
        epch.drop_bad() # MAYBE DELETE ???
        #print(epch.metadata)

        epch.baseline = None
        epch.metadata.to_csv((output_path+'/time_freq/'+dkey+'/sub-'+sub+'_epoch-'+epoch+'__metadata.csv'))

        freqs = np.logspace(*np.log10([1, 40]), num=30)
        n_cycles = np.logspace(*np.log10([3, 12]), num=30)
        
        tfr = tfr_morlet(mirror_evoke(epch), freqs=freqs,  n_cycles=n_cycles,
        average=False, use_fft=True, return_itc=False, decim=4, n_jobs=n_jobs)

        tfr = tfr.crop(tmin = -.75, tmax = 2.75) #trial by chn by freq by time, chop at 1.5s
        np.save((output_path+'/time_freq/'+dkey+'/sub-'+sub+'_epoch-'+epoch+'__times-128Hz.npy'), tfr.times)
        tfr.save((output_path+'/time_freq/'+dkey+'/sub-'+sub+'_epoch-'+epoch+'__tfr.h5'), overwrite=True)
        print(tfr.data.shape)


if args.run_tf:
    if subj_opt == "ALL":
        subjs_to_exclude = ["10338", "10377", "10381", "10383", "10385", "10387", "10389", "10391", "10392", "10514", 
                            "10524", "10528", "10586", "10694", "10698", "10700", "10703", "10852", "10853", "10855"] # , "10691", "10693", "10695", "10847", "10856", "11020", "11058"
        # -- generate raw subjects list
        epo_subjects = glob.glob(os.path.join(output_path, "preproc", "ICA_1HzCopy", ("sub-*_task-Quantum_cue_eeg-epo.fif")))
        subid_list = []
        for epo_file in epo_subjects:
            # pull out subject id number from raw file string
            sid = re.search("[0-9]{5}",epo_file)
            if sid:
                if sid.group(0) not in subjs_to_exclude:
                    subid_list.append(sid.group(0))
        print(subid_list)
    else: # ("sub-"+sub+"_task-Quantum_cue_eeg-epo.fif")
        #subjects = glob.glob(os.path.join(output_path,("sub-"+subj_opt+"_task-Quantum_cue_eeg-epo.fif")))
        subid_list = [subj_opt]
        print(subid_list)

    #########################################################################################################
    ##### time-frequency decomposition
    #########################################################################################################
    for sub in subid_list:
        for epoch in ['cue', 'feed']:
            
            # datetime object containing current date and time
            now = datetime.now()
            print("starting time: ", now)
            # dd/mm/YY H:M:S
            dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
            print("date and time =", dt_string)

            print('-------')
            print((f"generating Time-Freq for subject {sub} and epoch {epoch}"))
            print('-------')
            run_TFR(sub,epoch) # tfr data dim [trials, channels, freq_bins, sample_points]
            #tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
            #tfr = tfr[0] # pull mne object out of list
            #tfr_data = np.load(os.path.join(output_path,'time_freq',("sub-"+str(sub)+'__tfr_data.npy')))
            now = datetime.now()
            print("TFR done at ", now)
                

         



# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - -     Run PM REGRESSION     - - - - - - - - - - - - - - - - - - -
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# from scipy.stats import zscore
# import scipy.stats as stats
import statsmodels.formula.api as smf

num_cores = 55
num_perms = 1

def searchlight_reg(t, tfr_data, meta_df, dv_list, dv2_list, num_permutations=1):
    results_mod1 = {} # dictionary to save outputs from model1 to
    results_mod2 = {} # dictionary to save outputs from model2 to
    
    results_mod1_betas = np.zeros((tfr_data.shape[1], tfr_data.shape[2], len(dv_list)))  # results_mod1_betas[ch,f, didx] = res.params[DV] # should be beta
    results_mod2_betas = np.zeros((tfr_data.shape[1], tfr_data.shape[2], len(dv2_list)))  # results_mod2_betas[ch,f, didx] = res.params[DV] # should be beta
    for ch in range(tfr_data.shape[1]):
        for f in range(tfr_data.shape[2]):
            #for t in range(tfr_data.shape[3]):
            cur_IV = tfr_data[:,ch,f] # all trials for current channel, freq, and time point
            meta_df['Y'] = cur_IV
            
            if dv_list != []:
                # ---- RUN A MODEL WITH 1 DV
                for didx, DV in enumerate(dv_list):
                    model = smf.ols(formula = f"Y ~ {DV}", data=meta_df[["Y", DV]])
                    res = model.fit()
                    results_mod1_betas[ch,f, didx] = res.params[DV]
            
            if dv2_list != []:
                # ---- RUN A MODEL WITH 3 DV (hard code)
                for dv_idx in range(len(dv2_list)):
                    if dv_idx==0:
                        model_text = f"Y ~ {dv2_list[0]}"
                    else:
                        model_text += f" + {dv2_list[dv_idx]}"
                model = smf.ols(formula = model_text, data=meta_df)
                res = model.fit()
                # add model output to matrix that will be returned
                for didx, DV in enumerate(dv2_list):
                    results_mod2_betas[ch,f, didx] = res.params[DV] # should be beta
    
    if dv_list != []:
        results_mod1['time_point'] = t
    if dv2_list != []:
        results_mod2['time_point'] = t
    
    # if num_permutations <= 1:
    #     trial_prob = np.squeeze(trial_prob) # now 1D vec (frequency)
    #trial_prob = np.mean(trial_prob, axis=2) # average over permutations
    if dv_list != []:
        for didx, DV in enumerate(dv_list):
            results_mod1[DV] = results_mod1_betas[:,:, didx]
    
    if dv2_list != []:
        for didx, DV in enumerate(dv2_list):
            results_mod2[DV] = results_mod2_betas[:,:, didx]
    
    del results_mod1_betas, results_mod2_betas
    
    return {'model1':results_mod1, 'model2':results_mod2}


if args.run_tf_modulation:
    # subjs_to_exclude = ["10338", "10377", "10381", "10383", "10385", "10387", "10389", "10391", "10392", "10514", 
    #                     "10524", "10528", "10586", "10694", "10698", "10700", "10703", "10852", "10853", "10855"] # , "10691", "10693", "10695", "10847", "10856", "11020", "11058"
    # # -- generate raw subjects list
    # epo_subjects = glob.glob(os.path.join(output_path, "preproc", "ICA_1HzCopy", ("sub-*_task-Quantum_cue_eeg-epo.fif")))
    # subid_list = []
    # for epo_file in epo_subjects:
    #     # pull out subject id number from raw file string
    #     sid = re.search("[0-9]{5}",epo_file)
    #     if sid:
    #         if sid.group(0) not in subjs_to_exclude:
    #             subid_list.append(sid.group(0))
    # print(subid_list)
    
    subid_list = ["10083","10263","10376","10382","10384",
                  "10511","10513","10517","10518","10522",
                  "10526","10530","10693","10695","10697",
                  "10701","10704","10705","10731","10791",
                  "10844","10847","10848","10854","10856",
                  "11019","11020","11023","11024","11033",
                  "11036","11037","11039","11051","11053",
                  "11054","11058","11063"] # 38 subjects
    
    num_subs = len(subid_list)
    print("current tf analysis includes ", str(num_subs), " subjects ... subject list consists of \n", subid_list)
    
    # - - - - - -  Generate TF for individual subjects - - - - - -
    for dkey in ['1HzCopy','OrigData']:
        # make output directory if it doesn't already exist
        if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'univariate')) ):
            os.mkdir( os.path.join(output_path,'time_freq',dkey,'univariate') )

        
        for epoch in ['cue']: # ['cue', 'stim', 'feed', 'resp']:
            tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[0]}_epoch-cue__tfr.h5"))
            tfr_avg = tfr.copy().average()
            freqs = np.logspace(*np.log10([1, 40]), num=30)
            n_cycles = np.logspace(*np.log10([3, 12]), num=30)
            times = tfr.times.round(2)
            dv_list = ["pSpP_UwE"] #"pSpP_sD_prospective", "pSpP_UwE", "pSpP_sE_switch_next", "pSpP_tE_switch_next", "pSpP_cE_switch_next"] # ["pSpP_sD","pSpP_UwE"]  # ["pSpP_sE", "pSpP_cE", "pSpP_tE", "pSpP_entropy"] # ["state", "color", "task", "entropy"]
            dv2_list = ["pSpP_sD","pSpP_UwE"] #["pSpP_sU", "pSpP_cU", "pSpP_entropy"] # ["pSpP_sE", "pSpP_cE", "pSpP_entropy"] # ["state", "color", "task", "entropy"]
            results = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3], len(dv_list), len(subid_list)))
            results2 = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3], len(dv2_list), len(subid_list)))
            results_mec = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3], len(dv_list), len(subid_list)))
            results2_mec = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3], len(dv2_list), len(subid_list)))
            
            
            df_list = []
            sub_tfr_data_list = [] # np.zeros((len(subid_list), tfr.data.shape[0], tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3]))
            for sidx, sub in enumerate(subid_list):
                # -- load in current epoch data and drop bad epochs
                epch = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{subid_list[0]}_task-Quantum_{epoch}_eeg-epo.fif"))
                epch.info['bads']=[] # make sure no channels are marked as bad
                epch.drop_bad() # MAYBE DELETE ???
                
                # redefine freqs and times for plots/analyses AND load tfr data
                freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                #tfr_data = tfr.data # tfr dims: [0] trial by [1] chn by [2] freq by [3] time
                #print(tfr_data.shape[1])
                times = tfr.times.round(2)
                #print(times)
                
                # add state derivative and some other stuff in case we want it
                cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                sE = np.asarray(cur_df['pSpP_sE'])
                cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                sE_c = sE - 0.5
                switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                sE_switch = np.zeros(len(cur_df))
                sE_switch[switch_indices] = 1
                cur_df['pSpP_sE_switch'] = sE_switch
                cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                
                cE = np.asarray(cur_df['pSpP_cE'])
                cur_df['pSpP_cD'] = np.abs( cE - np.concatenate([np.asarray([0.5]), cE[:-1]]) ) # since we don't care direction
                cur_df['pSpP_cD_prospective'] = np.abs( cE - np.concatenate([cE[1:], np.asarray([0])]) )
                cE_c = np.asarray(cur_df['pSpP_cE']) - 0.5
                switch_indices = np.where( ((cE_c[:-1] >= 0) & (cE_c[1:] < 0) | (cE_c[:-1] < 0) & (cE_c[1:] >= 0)) )[0]
                cE_switch = np.zeros(len(cur_df))
                cE_switch[switch_indices] = 1
                cur_df['pSpP_cE_switch'] = cE_switch
                cur_df['pSpP_cE_switch_prev'] = np.concatenate([np.asarray([0]), cE_switch[:-1]])
                cur_df['pSpP_cE_switch_next'] = np.concatenate([cE_switch[1:], np.asarray([0])])
                
                tE_c = np.asarray(cur_df['pSpP_tE']) - 0.5
                switch_indices = np.where( ((tE_c[:-1] >= 0) & (tE_c[1:] < 0) | (tE_c[:-1] < 0) & (tE_c[1:] >= 0)) )[0]
                tE_switch = np.zeros(len(cur_df))
                tE_switch[switch_indices] = 1
                cur_df['pSpP_tE_switch'] = tE_switch
                cur_df['pSpP_tE_switch_prev'] = np.concatenate([np.asarray([0]), tE_switch[:-1]])
                cur_df['pSpP_tE_switch_next'] = np.concatenate([tE_switch[1:], np.asarray([0])])   
                
                entropy = np.asarray(cur_df['pSpP_entropy'])
                cur_df['pSpP_entropyD'] = np.abs( entropy - np.concatenate([np.asarray([0.5]), entropy[:-1]]) ) # since we don't care direction
                cur_df['pSpP_entropyD_prospective'] = np.abs( entropy - np.concatenate([entropy[1:], np.asarray([0])]) )
                
                # add uncertainty wieghted task infernece error
                # err2 = np.where(err==0, -1, err)
                # taskIe_11 = abs(np.array(tE)-0.5)*err2 # error is -1/0 correct, +1 incorrect
                acc = np.array(cur_df['task_accuracy']) # 0=err, 1=corr
                err = 1-acc  # 1=err, 0=corr
                err2 = np.where(err==0, -1, err) # -1=corr, 1=err
                cur_df['pSpP_UwE'] = abs(np.array(cur_df['pSpP_tE'])-0.5)*err2 # error is -1/0 correct, +1 incorrect
                
                model_est_correct =  cur_df.pSpP_tE.round() == cur_df.task_performed_code
                # mec_adj = np.asarray(np.where(model_est_correct[:-1]==True,1,0))+np.asarray(np.where(model_est_correct[1:]==True,1,0)) # ==2 means both usable
                # mec_adj = np.where(mec_adj==2, 1, 0)
                # cur_df['MEC_adj'] = np.concat([ [np.nan],mec_adj ])
                cur_df['MEC_adj'] = np.asarray(np.where(model_est_correct==True,1,0))
                
                cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 
                                 'pSpP_sE_switch_next', 'pSpP_tE_switch_next', 'pSpP_cE_switch_next', 
                                 'pSpP_sD_prospective', 'pSpP_UwE', 'MEC_adj', 
                                 'pSpP_cD_prospective', 'pSpP_entropyD_prospective']]
                # -- load epoch file
                tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                tfr.metadata = tfr_meta
                
                meta_df = tfr.metadata
                tfr_data = tfr.data 
                
                # -- zscore tfr data WITHIN channel and WITHIN freq bin
                tfr_data_zPC = np.ones(tfr_data.shape) * np.nan
                for ch in range(tfr_data.shape[1]):
                    for f in range(tfr_data.shape[2]):
                        for trl in range(tfr_data.shape[0]):
                            mean_val = np.mean(tfr_data[trl,ch,f,((times>-0.75)&(times<0))])
                            std_val = np.std(tfr_data[trl,ch,f,((times>-0.75)&(times<0))])
                            
                            tfr_data_zPC[trl,ch,f,:] = (tfr_data[trl,ch,f,:] - mean_val) / std_val
                            #print(tfr_data_z[trl,ch,f,:])
                # tfr_data_zAll = np.ones(tfr_data.shape) * np.nan
                # for ch in range(tfr_data.shape[1]):
                #     for f in range(tfr_data.shape[2]):
                #         for trl in range(tfr_data.shape[0]):
                #             mean_val = np.mean(tfr_data[trl,ch,f,((times>-0.75)&(times<2.75))]) # tmin = -.75, tmax = 2.75
                #             std_val = np.std(tfr_data[trl,ch,f,((times>-0.75)&(times<2.75))])
                            
                #             tfr_data_zAll[trl,ch,f,:] = (tfr_data[trl,ch,f,:] - mean_val) / std_val
                del tfr, tfr_data, epch # try to save some memory space
                    
                if np.any(np.isnan(tfr_data_zPC)):
                    print("crashing script bc there are still some nan")
                    "c"+2
                
                for mec_subset in [False,True]:
                    
                    if mec_subset:
                        mec_txt = "_MEC"
                        tfr_data_zPC = tfr_data_zPC[meta_df['MEC_adj']==1, :, :, :]
                        #tfr_data_zAll = tfr_data_zAll[meta_df['MEC_adj']==1, :, :, :]
                        meta_df = meta_df[meta_df['MEC_adj']==1]
                        
                    else:
                        mec_txt = ""
                                
                
                    # pull out metadata for regression
                    #meta_df = tfr.metadata # relevant cols: pSpP_sE, pSpP_cE, pSpP_tE, pSpP_entropy, pSpP_sPE, pSpP_cPE, pSpP_tPE, pSpP_sU, pSpP_cU, pSpP_tU, 
                    # !!! fix color belief
                    c_cU = 1 - np.abs(meta_df['pSpP_cE'] - 0.5)*2
                    meta_df['pSpP_cU'] = c_cU
                    # !!! adjust state belief the same way to be safe
                    c_sU = 1 - np.abs(meta_df['pSpP_sE'] - 0.5)*2
                    meta_df['pSpP_sU'] = c_sU
                    #print(meta_df.columns)
                    meta_df['Y'] = np.nan # set at NaN to start, replace in loop below
                    
                    
                    df_list.append(meta_df)
                    
                    
                    
                    print("\nstarting time: ", datetime.now()) # dd/mm/YY H:M:S
                    print('-------')
                    print((f"running REGRESSION for subject {sub} and epoch {epoch}"))
                    print('-------')
                    
                    # ---- PARALLEL. np.squeeze(tfr_data_full[:,:,:,t])                                                               t, tfr_data_full, y, meta_df, num_permutations=1
                    results_dict = Parallel(n_jobs=num_cores, verbose=2)( delayed(searchlight_reg)(i, np.squeeze(tfr_data_zPC[:,:,:,i]), meta_df, dv_list, dv2_list, num_permutations=num_perms) for i in range(len(times)) )
                    #results_mod1 = results['model1']
                    #results_mod2 = results['model2']
                    # results keys: 't', 'trial_prob', (optional) 'alpha025', alpha05
                    # -- reformat results
                    if dv_list != []:
                        results_betas_mod1 = np.zeros((tfr_data_zPC.shape[1], tfr_data_zPC.shape[2], tfr_data_zPC.shape[3], len(dv_list)))
                    if dv2_list != []:
                        results_betas_mod2 = np.zeros((tfr_data_zPC.shape[1], tfr_data_zPC.shape[2], tfr_data_zPC.shape[3], len(dv2_list)))
                    for t in np.arange(len(results_dict)):
                        if dv_list != []:
                            for didx, DV in enumerate(dv_list):
                                results_betas_mod1[:,:,t, didx] = results_dict[t]['model1'][DV]
                        if dv2_list != []:
                            for didx, DV in enumerate(dv2_list):
                                results_betas_mod2[:,:,t, didx] = results_dict[t]['model2'][DV]
                    
                    if mec_subset:
                        if dv_list != []:
                            results_mec[:,:,:, :, sidx] = results_betas_mod1 # dims: [0] chn by [1] freq by [2] time by [3] DV by [4] subject
                        if dv2_list != []:
                            results2_mec[:,:,:, :, sidx] = results_betas_mod2 # dims: [0] chn by [1] freq by [2] time by [3] DV by [4] subject
                    else:
                        if dv_list != []:
                            results[:,:,:, :, sidx] = results_betas_mod1 # dims: [0] chn by [1] freq by [2] time by [3] DV by [4] subject
                        if dv2_list != []:
                            results2[:,:,:, :, sidx] = results_betas_mod2 # dims: [0] chn by [1] freq by [2] time by [3] DV by [4] subject
                    print("finish time: ", datetime.now(), "\n") # dd/mm/YY H:M:S
                    
            if dv_list != []:   
                for didx, DV in enumerate(dv_list):
                    np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV_epoch-'+epoch+'__'+DV+'-zPC__betas.npy'), np.squeeze(results[:,:,:, didx, :]))
                    np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV_epoch-'+epoch+'__'+DV+'-zPC_MEC__betas.npy'), np.squeeze(results_mec[:,:,:, didx, :]))
            if dv2_list != []:
                for didx, DV in enumerate(dv2_list):
                    np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV_epoch-'+epoch+'__'+DV+'-zPC__betas.npy'), np.squeeze(results2[:,:,:, didx, :]))
                    np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV_epoch-'+epoch+'__'+DV+'-zPC_MEC__betas.npy'), np.squeeze(results2_mec[:,:,:, didx, :]))
                
            
            for mec_subset in [False,True]:
                    
                if mec_subset:
                    mec_txt = "_MEC"
                    c_results = results_mec
                    c_results2 = results2_mec
                else:
                    mec_txt = "" 
                    c_results = results
                    c_results2 = results2
                    
                # now that we created a results file with data for all subjects, do t-tests
                print('-------')
                print((f"running SIGNIFICANCE TESTS for epoch {epoch}"))
                print('-------')
                # ---- loop through each freq and time
                if dv_list != []:
                    for didx, DV in enumerate(dv_list):
                        r_group_stats = np.ones((results.shape[0], results.shape[1], results.shape[2], 2)) * np.nan # dims: freq x time x t=0|p=1
                        ch_masks = np.zeros((r_group_stats.shape[0], r_group_stats.shape[1], r_group_stats.shape[2])) # dims: [chans, freq, time]
                        for ch in range(r_group_stats.shape[0]):
                            tmp_M1 = np.zeros((num_subs, r_group_stats.shape[1], r_group_stats.shape[2])) # dims: [subs, freq, time]
                            for f in range(r_group_stats.shape[1]):
                                for t in range(r_group_stats.shape[2]):
                                    r_group_stats[ch,f,t,0], r_group_stats[ch,f,t,1] = stats.ttest_1samp(np.asarray(c_results[ch,f,t,didx,:]), popmean=0, nan_policy='omit')
                                    tmp_M1[:,f,t] = c_results[ch, f, t, didx, :]  # : = sidx  # dims: [0] chn by [1] freq by [2] time by [3] DV by [4] subject
                            # mask calculation per channel
                            mask, mat = matrix_permutation(tmp_M1, np.zeros(tmp_M1.shape), threshold=1.96, p=0.05, ttest=True)
                            ch_masks[ch,:,:] = mask
                        
                        print("saving out group averaged files for ", DV," and ", epoch," now")
                        np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tvals.npy'), r_group_stats[:,:,:,0])
                        np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__pvals.npy'), r_group_stats[:,:,:,1])

                        print("saving out group averaged files for ", DV," and ", epoch," now")
                        # ---- convert decoding ttests to nii file
                        tfr_pval = tfr_avg.copy()
                        tfr_tval = tfr_avg.copy()
                        tfr_tval_masked = tfr_avg.copy()
                        tfr_tval.data = r_group_stats[:,:,:,0]
                        tfr_tval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_tvals.h5'), overwrite=True)
                        tfr_pval.data = r_group_stats[:,:,:,1]
                        tfr_pval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_pvals.h5'), overwrite=True)
                        tfr_tval_masked.data = r_group_stats[:,:,:,0]*ch_masks
                        tfr_tval_masked.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_tvals-masked.h5'), overwrite=True)
                    

                print('-------')
                print((f"running SIGNIFICANCE TESTS for epoch {epoch}"))
                print('-------')
                # ---- loop through each freq and time
                if dv2_list != []:
                    for didx, DV in enumerate(dv2_list):
                        r_group_stats = np.ones((results2.shape[0], results2.shape[1], results2.shape[2], 2)) * np.nan # dims: chans x freq x time x t=0|p=1
                        ch_masks2 = np.zeros((r_group_stats.shape[0], r_group_stats.shape[1], r_group_stats.shape[2])) # dims: [chans, freq, time]
                        for ch in range(r_group_stats.shape[0]):
                            tmp_M1 = np.zeros((num_subs, r_group_stats.shape[1], r_group_stats.shape[2])) # dims: [subs, freq, time]
                            for f in range(r_group_stats.shape[1]):
                                for t in range(r_group_stats.shape[2]):
                                    r_group_stats[ch,f,t,0], r_group_stats[ch,f,t,1] = stats.ttest_1samp(np.asarray(c_results2[ch,f,t,didx,:]), popmean=0, nan_policy='omit')
                                    tmp_M1[:,f,t] = c_results2[ch, f, t, didx, :] # : = sidx
                            # mask calculation per channel
                            mask2, mat2 = matrix_permutation(tmp_M1, np.zeros(tmp_M1.shape), threshold=1.96, p=0.05, ttest=True)
                            ch_masks2[ch,:,:] = mask2
                        
                        print("saving out group averaged files for ", DV," and ", epoch," now")
                        np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tvals.npy'), r_group_stats[:,:,:,0])
                        np.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__pvals.npy'), r_group_stats[:,:,:,1])

                        print("saving out group averaged files for ", DV," and ", epoch," now")
                        # ---- convert decoding ttests to nii file
                        tfr_pval = tfr_avg.copy()
                        tfr_tval = tfr_avg.copy()
                        tfr_tval_masked = tfr_avg.copy()
                        tfr_tval.data = r_group_stats[:,:,:,0]
                        tfr_tval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_tvals.h5'), overwrite=True)
                        tfr_pval.data = r_group_stats[:,:,:,1]
                        tfr_pval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_pvals.h5'), overwrite=True)
                        tfr_tval_masked.data = r_group_stats[:,:,:,0]*ch_masks2
                        tfr_tval_masked.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-'+str(len(dv2_list))+'DV__epoch-'+epoch+'__'+DV+'-zPC'+mec_txt+'__tfr_tvals-masked.h5'), overwrite=True)
            
            
            # # ----- extra comparisons
            # sU_results = np.load( (output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV_epoch-'+epoch+'__pSpP_sU-zPC__betas.npy') ) # results[ch, f, t, sdix]
            # cU_results = np.load( (output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV_epoch-'+epoch+'__pSpP_cU-zPC__betas.npy') ) # results[ch, f, t, sdix]
            
            # cU_tfr_tval_masked = mne.time_frequency.read_tfrs((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__pSpP_cU-zPC__tfr_tvals-masked.h5'))
            # sU_tfr_tval_masked = mne.time_frequency.read_tfrs((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__pSpP_sU-zPC__tfr_tvals-masked.h5'))
            # cU_sU_tfr = cU_tfr_tval_masked.copy()
            
            # cU_tfr_tval_masked_data = cU_tfr_tval_masked.data
            # sU_tfr_tval_masked_data = sU_tfr_tval_masked.data
            
            # cU_sU_ttest_tval = np.zeros((cU_tfr_tval_masked_data.shape[0], cU_tfr_tval_masked_data.shape[1], cU_tfr_tval_masked_data.shape[2]))
            # cU_sU_ttest_pval = np.zeros((cU_tfr_tval_masked_data.shape[0], cU_tfr_tval_masked_data.shape[1], cU_tfr_tval_masked_data.shape[2]))
            # for ch in range(cU_tfr_tval_masked_data.shape[0]):
            #     for f in range(cU_tfr_tval_masked_data.shape[1]):
            #         for t in range(cU_tfr_tval_masked_data.shape[2]):
            #             # results[ch, f, t, didx, sdix] # didx of 0="pSpP_sU", 1="pSpP_cU"
            #             cU_sU_ttest_tval[ch,f,t], cU_sU_ttest_pval[ch,f,t] = stats.ttest_ind(cU_results[ch, f, t, :], sU_results[ch, f, t, :], equal_var=False) # cU - sU
            # tfr_pval = tfr_avg.copy()
            # tfr_tval = tfr_avg.copy()
            # tfr_tval.data = cU_sU_ttest_tval
            # tfr_tval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__ttest-cU-sU-zAll__tfr_tvals.h5'), overwrite=True)
            # tfr_pval.data = cU_sU_ttest_pval
            # tfr_pval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__ttest-cU-sU-zAll__tfr_pvals.h5'), overwrite=True)
            
            # # ----- extra comparisons
            # sU_results2 = np.load( (output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DV_epoch-'+epoch+'__pSpP_sU-zPC__betas.npy') )
            # cU_results2 = np.load( (output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DV_epoch-'+epoch+'__pSpP_cU-zPC__betas.npy') )
            
            # cU_tfr_tval_masked = mne.time_frequency.read_tfrs((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__pSpP_cU-zPC__tfr_tvals-masked.h5'))
            # sU_tfr_tval_masked = mne.time_frequency.read_tfrs((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__pSpP_sU-zPC__tfr_tvals-masked.h5'))
            # cU_sU_tfr = cU_tfr_tval_masked.copy()
            
            # cU_tfr_tval_masked_data = cU_tfr_tval_masked.data
            # sU_tfr_tval_masked_data = sU_tfr_tval_masked.data
            
            # cU_sU_ttest_tval = np.zeros((cU_tfr_tval_masked_data.shape[0], cU_tfr_tval_masked_data.shape[1], cU_tfr_tval_masked_data.shape[2]))
            # cU_sU_ttest_pval = np.zeros((cU_tfr_tval_masked_data.shape[0], cU_tfr_tval_masked_data.shape[1], cU_tfr_tval_masked_data.shape[2]))
            # for ch in range(cU_tfr_tval_masked_data.shape[0]):
            #     for f in range(cU_tfr_tval_masked_data.shape[1]):
            #         for t in range(cU_tfr_tval_masked_data.shape[2]):
            #             # results[ch, f, t, didx, sdix] # didx of 0="pSpP_sU", 1="pSpP_cU"
            #             cU_sU_ttest_tval[ch,f,t], cU_sU_ttest_pval[ch,f,t] = stats.ttest_ind(cU_results[ch, f, t, :], sU_results[ch, f, t, :], equal_var=False) # cU - sU
            # tfr_pval = tfr_avg.copy()
            # tfr_tval = tfr_avg.copy()
            # tfr_tval.data = cU_sU_ttest_tval
            # tfr_tval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__ttest-cU-sU-zPC__tfr_tvals.h5'), overwrite=True)
            # tfr_pval.data = cU_sU_ttest_pval
            # tfr_pval.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-1DV__epoch-'+epoch+'__ttest-cU-sU-zPC__tfr_pvals.h5'), overwrite=True)
            
            # cU_tfr_tval_masked_data_binary = np.where(cU_tfr_tval_masked_data>0, 1, 0)
            # sU_tfr_tval_masked_data_binary = np.where(sU_tfr_tval_masked_data>0, 1, 0)
            # cU_sU_tfr.data = cU_tfr_tval_masked_data_binary
            # cU_sU_tfr.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DVsU-3DVcU__epoch-'+epoch+'__cU-binary-zPC__tfr.h5'), overwrite=True)
            # cU_sU_tfr.data = sU_tfr_tval_masked_data_binary
            # cU_sU_tfr.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DVsU-3DVcU__epoch-'+epoch+'__sU-binary-zAll__tfr.h5'), overwrite=True)
            
            # # grab individual subject values and contrast color and state
            
            # diff_cU_sU_data_binary = cU_tfr_tval_masked_data_binary - sU_tfr_tval_masked_data_binary
            # cU_sU_tfr.data = diff_cU_sU_data_binary # pos means .cU. > sU ... neg means .sU. > cU
            # cU_sU_tfr.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DVsU-3DVcU__epoch-'+epoch+'__cU1zPC_sU-1zAll__tfr.h5'), overwrite=True)
            
            # overlap_cU_sU_data_binary = cU_tfr_tval_masked_data_binary + sU_tfr_tval_masked_data_binary
            # overlap_cU_sU_data_binary = np.where(overlap_cU_sU_data_binary>1, 2, 0)
            # tmp = overlap_cU_sU_data_binary + diff_cU_sU_data_binary # -1=sU ... 1 = cU ... 2 = both ... 0 = neither
            # cU_sU_tfr.data = np.where(tmp==-1, 3, tmp) #  1 = cU ... 2 = both ... 3 = sU ... 0 = neither
            
            # cU_sU_tfr.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DVsU-3DVcU__epoch-'+epoch+'__cUzPC-sUzAll__tfr.h5'), overwrite=True)
            
            # cU_sU_tfr.data = np.where(tmp==2, 1, 0)
            # cU_sU_tfr.save((output_path+'/time_freq/'+dkey+'/univariate/GroupAnalysis-'+str(len(subid_list))+'__model-3DVsU-3DVcU__epoch-'+epoch+'__joint__tfr.h5'), overwrite=True)
            





# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
# - - - - - - - - - - - - - - - -       Run DECODING        - - - - - - - - - - - - - - - - - - -
# ----------------------------------------------------------------------------------------------- 
# ----------------------------------------------------------------------------------------------- 
import scipy.linalg
from decoding_functions import decoding_JPprediction_bootstrap, bootstrap_jp

if args.run_decoding:
    warnings.filterwarnings("ignore")
    # # generate subject list
    # subjs_to_exclude = ["10338", "10377", "10381", "10383", "10385", "10387", "10389", "10391", "10392", "10514", 
    #                     "10524", "10528", "10586", "10694", "10698", "10700", "10703", "10852", "10853", "10855"] # , "10691", "10693", "10695", "10847", "10856", "11020", "11058"
    # # -- generate raw subjects list
    # epo_subjects = sorted(glob.glob(os.path.join(output_path, "preproc", "ICA_1HzCopy", ("sub-*_task-Quantum_cue_eeg-epo.fif"))))
    # subid_list = []
    # for epo_file in epo_subjects:
    #     # pull out subject id number from raw file string
    #     sid = re.search("[0-9]{5}",epo_file)
    #     if sid:
    #         if sid.group(0) not in subjs_to_exclude:
    #             subid_list.append(sid.group(0))
    # print(subid_list)
    
    if subj_opt == "ALL":
        # subjs_to_exclude = ["10338", "10377", "10381", "10383", "10385", "10387", "10389", "10391", "10392", "10514", 
        #                     "10524", "10528", "10586", "10694", "10698", "10700", "10703", "10852", "10853", "10855"] # , "10691", "10693", "10695", "10847", "10856", "11020", "11058"
        # # -- generate raw subjects list
        # epo_subjects = glob.glob(os.path.join(output_path, "preproc", "ICA_1HzCopy", ("sub-*_task-Quantum_cue_eeg-epo.fif")))
        # subid_list = []
        # for epo_file in epo_subjects:
        #     # pull out subject id number from raw file string
        #     sid = re.search("[0-9]{5}",epo_file)
        #     if sid:
        #         if sid.group(0) not in subjs_to_exclude:
        #             subid_list.append(sid.group(0))
        # print(subid_list)
        
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        print(subid_list)
        print(len(subid_list))
        
    else: # ("sub-"+sub+"_task-Quantum_cue_eeg-epo.fif")
        subid_list = [subj_opt]
        print(subid_list)

    if not(args.searchlight):
        #########################################################################################################
        ##### DECODING
        #########################################################################################################
        radius = 5 # what is the radius of the searchlight? using 4mm here. Should it be larger?
        num_cores = 75
        num_perms = 1
        
        for dkey in ['1HzCopy']: # 1HzCopy
            # make output directory if it doesn't already exist
            if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'decoding_all_chans')) ):
                os.mkdir( os.path.join(output_path,'time_freq',dkey,'decoding_all_chans') )

            for sub in subid_list:
                
                for epoch in ['feed']: # ['cue', 'stim', 'feed', 'resp']:
                    
                    # datetime object containing current date and time
                    now = datetime.now()
                    print("starting time: ", now) # dd/mm/YY H:M:S
                    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
                    print("date and time =", dt_string)

                    print('-------')
                    print((f"running DECODING for subject {sub} and epoch {epoch}"))
                    print('-------')
                    
                    for to_predict in ["state"]: #, "state", "task", "color", "entropy", "jointP"]:
                        print("   running probabalistic decoding with ", to_predict)
                        tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                        times = tfr.times.round(2)
                        freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                        
                        
                        # add state derivative and some other stuff in case we want it
                        cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                        sE = np.asarray(cur_df['pSpP_sE'])
                        cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                        cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                        sE_c = sE - 0.5
                        switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                        sE_switch = np.zeros(len(cur_df))
                        sE_switch[switch_indices] = 1
                        cur_df['pSpP_sE_switch'] = sE_switch
                        cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                        cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                        # add uncertainty wieghted task infernece error
                        # err2 = np.where(err==0, -1, err)
                        # taskIe_11 = abs(np.array(tE)-0.5)*err2 # error is -1/0 correct, +1 incorrect
                        err = np.array(cur_df['task_accuracy'])
                        err2 = np.where(err==0, -1, err)
                        cur_df['pSpP_UwE'] = abs(np.array(cur_df['pSpP_tE'])-0.5)*err2 # error is -1/0 correct, +1 incorrect
                        
                        cE = np.asarray(cur_df['pSpP_cE'])
                        cur_df['pSpP_cD'] = np.abs( cE - np.concatenate([np.asarray([0.5]), cE[:-1]]) ) # since we don't care direction
                        cur_df['pSpP_cD_prospective'] = np.abs( cE - np.concatenate([cE[1:], np.asarray([0])]) )
                        
                        tE = np.asarray(cur_df['pSpP_tE'])
                        cur_df['pSpP_tD'] = np.abs( tE - np.concatenate([np.asarray([0.5]), tE[:-1]]) ) # since we don't care direction
                        cur_df['pSpP_tD_prospective'] = np.abs( tE - np.concatenate([tE[1:], np.asarray([0])]) )
                        
                        model_est_correct =  cur_df.pSpP_tE.round() == cur_df.task_performed_code
                        # mec_adj = np.asarray(np.where(model_est_correct[:-1]==True,1,0))+np.asarray(np.where(model_est_correct[1:]==True,1,0)) # ==2 means both usable
                        # mec_adj = np.where(mec_adj==2, 1, 0)
                        # cur_df['MEC_adj'] = np.concat([ [np.nan],mec_adj ])
                        cur_df['MEC_adj'] = np.asarray(np.where(model_est_correct==True,1,0))
                        
                        cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_cD', 'pSpP_tD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next','pSpP_sD_prospective','pSpP_UwE','MEC_adj']]
                        # -- load epoch file
                        tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                        tfr.metadata = tfr_meta
                        
                        if to_predict != "jointP":
                            #### load data and model outputs
                            if to_predict == "state":
                                Y = tfr.metadata.pSpP_sE.values
                            elif to_predict == "stateContrast":
                                Y = tfr.metadata.pSpP_sE.values
                                task_accuracy = tfr.metadata.task_accuracy.values
                                state_switch = tfr.metadata.pSpP_sE_switch.values
                            elif to_predict == "task":
                                Y = tfr.metadata.pSpP_tE.values
                            elif to_predict == "taskD":
                                Y = tfr.metadata.pSpP_tD.values
                            elif to_predict == "color":
                                Y = tfr.metadata.pSpP_cE.values
                            elif to_predict == "colorD":
                                Y = tfr.metadata.pSpP_cD.values
                            elif to_predict == "colorProportion":
                                Y = tfr.metadata.amb_r.values # true proportion of red
                            elif to_predict == "entropy":
                                Y = tfr.metadata.pSpP_entropy.values
                            elif to_predict == "stateD":
                                Y = tfr.metadata.pSpP_sD_prospective.values # I want prospective updating so I can see where updating might happen after neg feedback
                            if to_predict != "entropy":
                                Y = np.where(Y<.05, (Y + ((1/len(Y))/2)), Y) # avoid 0
                                Y = np.where(Y>.95, (Y - ((1/len(Y))/2)), Y) # avoid 1
                                Y = np.log(Y / (1-Y))
                        else:
                            # JOINT P 
                            p_s = tfr.metadata.pSpP_sE.values  
                            p_c = tfr.metadata.pSpP_cE.values 
                            jointP = np.stack([(1 - p_s) * (1 - p_c), (1 - p_s) * p_c, p_s * (1 - p_c), p_s * p_c ], axis=1)
                            Y = np.argmax(jointP, axis=1)  #take the max
                            Y = Y.astype(int)
                            
                        if np.any(np.isnan(Y)):
                            print("crashing script bc there are still some nan")
                            "c"+2
                            
                        print("\nstart time:-", datetime.now())
                        
                        for mec_subset in [False,True]:
                            #decoding_prediction(tfr, output_path, sub, Y, to_predict, epoch, dkey, num_permutations=num_perms, n_jobs=1) # RUN DECODING
                            # ---- using joblib
                            if to_predict == "state":
                                Y = tfr.metadata.pSpP_sE.values
                            meta_df = tfr.metadata
                            tfr_data = tfr.data 
                            
                            if mec_subset:
                                mec_txt = "_MEC"
                                if to_predict == "jointP":
                                    jointP = jointP[meta_df['MEC_adj']==1]
                                tfr_data = tfr_data[meta_df['MEC_adj']==1, :, :, :]
                                Y = Y[meta_df['MEC_adj']==1]
                                meta_df = meta_df[meta_df['MEC_adj']==1]
                            else:
                                mec_txt = ""
                                
                            if to_predict == 'state':
                                # equalize state counts
                                trials_to_keep = []
                                for blk in np.unique(meta_df.block):
                                    tmp = np.round(Y[meta_df.block == blk])
                                    num_trls = len(Y[meta_df.block == blk])
                                    blk_inds = np.ones(len(tmp))
                                    # if difference in conditions greater than 2, drop some trials
                                    removing_inds = True
                                    if (tmp.sum() - (num_trls/2)) > 2: 
                                        # more 1s than 0s
                                        diff_val = int(np.abs( (tmp.sum() - (num_trls/2)) ))
                                        inds = np.where(tmp==1)[0]
                                        inds_to_remove = inds[:diff_val]
                                    elif ((num_trls/2) - tmp.sum()) > 2: 
                                        # more 0s than 1s
                                        diff_val = int(np.abs( ((num_trls/2) - tmp.sum()) ))
                                        inds = np.where(tmp==0)[0]
                                        inds_to_remove = inds[:diff_val]
                                    else:
                                        removing_inds = False
                                    if removing_inds:
                                        blk_inds[inds_to_remove] = 0
                                    trials_to_keep.append(blk_inds)
                                subset_keep = np.concat(trials_to_keep)
                                # reduce Y and tfr
                                Y = Y[subset_keep.astype(bool)]
                                meta_df = meta_df[subset_keep.astype(bool)]
                                tfr_data = tfr_data[subset_keep.astype(bool)]
                                    
                                
                            if to_predict != "jointP": #                                                               t, tfr_data_full, y, meta_df, num_permutations=1
                                results = Parallel(n_jobs=num_cores, verbose=2)( delayed(decoding_prediction_parallel)(i, tfr_data, Y, meta_df, num_permutations=num_perms) for i in range(len(tfr.times)) )
                                # results keys: 't', 'trial_prob', 'trial_predict', (optional) 'alpha025', alpha05
                                
                                if to_predict != "stateContrast": 
                                    # -- reformat results
                                    c_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    for t in np.arange(len(results)):
                                        c_trial_prob[:,t] = results[t]['trial_prob']
                                    if num_perms <= 1:
                                        np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'), c_trial_prob)
                                    else:
                                        np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r__{num_permutations}permutations.npy'), c_trial_prob)
                                    
                                else:
                                    # if running state contrast, we need to group performance by accuracy and switch
                                    # -- reformat results
                                    correct_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    incorrect_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    repeat_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    switch_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    CminusI_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    RminusS_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                    for t in np.arange(len(results)):
                                        # -- now split by task accuracy before correlating
                                        tmp_correct = results[t]['trial_predict'][(task_accuracy==1),:]
                                        tmp_incorrect = results[t]['trial_predict'][(task_accuracy==0),:]
                                        for f in range(tfr_data.shape[2]):
                                            correct_trial_prob[f,t] = np.corrcoef(tmp_correct[:,f], Y[(task_accuracy==1)])[0,1]
                                            incorrect_trial_prob[f,t] = np.corrcoef(tmp_incorrect[:,f], Y[(task_accuracy==0)])[0,1]
                                            CminusI_trial_prob[f,t] = correct_trial_prob[f,t] - incorrect_trial_prob[f,t]
                                        # -- now split by state switch before correlating
                                        tmp_repeat = results[t]['trial_predict'][(state_switch==0),:]
                                        tmp_switch = results[t]['trial_predict'][(state_switch==1),:]
                                        for f in range(tfr_data.shape[2]):
                                            repeat_trial_prob[f,t] = np.corrcoef(tmp_repeat[:,f], Y[(state_switch==0)])[0,1]
                                            switch_trial_prob[f,t] = np.corrcoef(tmp_switch[:,f], Y[(state_switch==1)])[0,1]
                                            RminusS_trial_prob[f,t] = repeat_trial_prob[f,t] - switch_trial_prob[f,t]
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-correct__r.npy'), correct_trial_prob)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-incorrect__r.npy'), incorrect_trial_prob)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-repeat__r.npy'), repeat_trial_prob)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-switch__r.npy'), switch_trial_prob)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-CminusI__r.npy'), CminusI_trial_prob)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-RminusS__r.npy'), RminusS_trial_prob)
                            else:
                                results = Parallel(n_jobs=num_cores, verbose=2)( delayed(decoding_JPprediction_parallel)(i, tfr_data, Y, meta_df, jointP, num_permutations=num_perms) for i in range(len(tfr.times)) )
                                # results keys: 't', 'accuracy', 'loss', kl_divergence', (optional) 'alpha025', alpha05
                                # -- reformat results
                                c_accuracy = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                c_chance = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                c_loss = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                c_klDiv = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                c_predicted_proba = np.zeros((tfr_data.shape[0], jointP.shape[1], tfr_data.shape[2], len(results))) # dims: freq x time
                                c_predicted_class = np.zeros((tfr_data.shape[0], tfr_data.shape[2], len(results))) # dims: freq x time
                                for t in np.arange(len(results)):
                                    c_accuracy[:,t] = results[t]['accuracy']
                                    c_loss[:,t] = results[t]['log_loss']
                                    c_klDiv[:,t] = results[t]['kl_divergence']
                                    c_predicted_proba[:,:,:,t] = results[t]['predicted_proba'] # dims: trial x classes x freq x time
                                    c_predicted_class[:,:,t] = results[t]['predicted_class'] # dims: trial x freq x time
                                    
                                # results = decoding_JPprediction_bootstrap(tfr_data, Y, meta_df, jointP, num_cores = num_cores)
                                # c_accuracy = results['accuracy'] # dims: freq x time
                                # c_chance = results['chance_values'] # dims: freq x time
                                # c_loss = results['log_loss'] # dims: freq x time
                                # c_klDiv = results['kl_divergence'] # dims: freq x time
                                # c_predicted_proba = results['predicted_proba'] # dims: trial x classes x freq x time
                                # c_predicted_class = results['predicted_class'] # dims: trial x freq x time
                                
                                # calculate trial to trial changes in dist. using jensen shannon (symmetric KL div.)
                                if epoch == 'cue':
                                    jointP_derivative = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3])) # trial x freq x time
                                    pp_Nminus1 = np.concat([np.ones((1,c_predicted_proba.shape[1],c_predicted_proba.shape[2],c_predicted_proba.shape[3]))*0.5, 
                                                                    c_predicted_proba[:-1, :, :, :]])
                                    #pp_N = c_predicted_proba[1:, :, :, :]
                                    for t in np.arange(tfr_data.shape[3]):
                                        for f in np.arange(tfr_data.shape[2]):
                                            jointP_derivative[:,f,t] = distance.jensenshannon(pp_Nminus1[:,:,f,t], c_predicted_proba[:,:,f,t], axis=1) # calculate for each freq and timePt
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+mec_txt+'__jointP_derivative.npy'), jointP_derivative)
                                if epoch == 'feed':
                                    jointP_derivative = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3])) # trial x freq x time
                                    pp_Nplus1 = np.concat([c_predicted_proba[1:, :, :, :], 
                                                           np.ones((1,c_predicted_proba.shape[1],c_predicted_proba.shape[2],c_predicted_proba.shape[3]))*0.5])
                                    #pp_N = c_predicted_proba[1:, :, :, :]
                                    for t in np.arange(tfr_data.shape[3]):
                                        for f in np.arange(tfr_data.shape[2]):
                                            jointP_derivative[:,f,t] = distance.jensenshannon(pp_Nplus1[:,:,f,t], c_predicted_proba[:,:,f,t], axis=1) # calculate for each freq and timePt
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+mec_txt+'__jointP_derivative.npy'), jointP_derivative)
                                
                                if num_perms <= 1:
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'), c_accuracy)
                                    # np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__chance.npy'), c_chance)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__loss.npy'), c_loss)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__kld.npy'), c_klDiv)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__predicted_proba.npy'), c_predicted_proba)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__predicted_class.npy'), c_predicted_class)
                                else:
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy__{num_permutations}permutations.npy'), c_accuracy)
                                    #np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__chance__{num_permutations}permutations.npy'), c_chance)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__loss__{num_permutations}permutations.npy'), c_loss)
                                    np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__kld__{num_permutations}permutations.npy'), c_klDiv)
                        
                        print("\nfinish time:-", datetime.now())
                        
                        
                        print('-------')
                        print("loading in full results to generate plots...")
                        print('-------')
                        if to_predict != "jointP":
                            if to_predict != "stateContrast":
                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                                if num_perms==1:
                                    c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                            else:
                                correct_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-correct__r.npy') )
                                incorrect_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-incorrect__r.npy') )
                                repeat_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-repeat__r.npy') )
                                switch_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-switch__r.npy') )
                                CminusI_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-CminusI__r.npy') )
                                RminusS_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-RminusS__r.npy') )
                            c_vmin = -.25
                            c_vmax = .25
                            c_center = 0
                        else:        
                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'))
                            if num_perms==1:
                                c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                            try:
                                c_chance = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__chance.npy'))
                                c_center = np.nanmean(c_chance) # using average chance value from bootstrapping #.25
                            except:
                                c_center = 0.25
                            c_vmin = c_center - 0.2
                            c_vmax = c_center + 0.2
                        
                        if to_predict != "stateContrast":
                            # -- make a plot of decoding results (y-axis=freq x-axis=time)
                            plot_df = pd.DataFrame(c_trial_prob, index=freqs, columns=times)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=np.round(freqs,3), 
                                            cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center)
                            # Downsample the ticks: Keep only every 10th label
                            ticks = ax.get_xticks()
                            labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
                            # Assign original label text to the indices we want to keep
                            for i in range(0, len(ticks), 26):
                                if i < len(ticks):
                                    labels[i] = ax.get_xticklabels()[i].get_text()
                            # Apply the downsampled ticks & labels
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            plt.xlabel("time point")
                            plt.ylabel("frequency bin")
                            plt.title("sub-"+sub)
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r__plot-128Hz.png'))
                            else:
                                plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy__plot-128Hz.png'))
                            plt.close()
                            
                            # try:
                            #     # -- make a plot of decoding results (y-axis=freq x-axis=time)
                            #     plot_df = pd.DataFrame(jointP_derivative.mean(axis=0), index=freqs, columns=times)
                            #     ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=np.round(freqs,3), 
                            #                     cmap="coolwarm") #, vmin=c_vmin, vmax=c_vmax, center=c_center)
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
                            #     plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__JPderivative__plot-128Hz.png'))
                            #     plt.close()
                            # except:
                            #     print("no plot")
                            
                        else:
                            sc_dict = {"correct":correct_trial_prob,
                                       "incorrect":incorrect_trial_prob,
                                       "repeat":repeat_trial_prob,
                                       "switch":switch_trial_prob,
                                       "CminusI":CminusI_trial_prob,
                                       "RminusS":RminusS_trial_prob}
                            for sc in sc_dict.keys():
                                c_trial_prob = sc_dict[sc]
                                # -- make a plot of decoding results (y-axis=freq x-axis=time)
                                plot_df = pd.DataFrame(c_trial_prob, index=freqs, columns=times)
                                ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=np.round(freqs,3), 
                                                cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center)
                                # Downsample the ticks: Keep only every 10th label
                                ticks = ax.get_xticks()
                                labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
                                # Assign original label text to the indices we want to keep
                                for i in range(0, len(ticks), 26):
                                    if i < len(ticks):
                                        labels[i] = ax.get_xticklabels()[i].get_text()
                                # Apply the downsampled ticks & labels
                                ax.set_xticks(ticks[::26])
                                ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                                plt.xlabel("time point")
                                plt.ylabel("frequency bin")
                                plt.title("sub-"+sub)
                                plt.show()
                                plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r__plot-128Hz.png'))
                                plt.close()
                    
                    
    else:
        #########################################################################################################
        ##### SEARCHLIGHT DECODING
        #########################################################################################################
        radius = 5 # what is the radius of the searchlight? using 4mm here. Should it be larger?
        num_cores = 35
        num_perms = 1
        
        for dkey in ['1HzCopy']: #'1HzCopy','OrigData']:
            # make output directory if it doesn't already exist
            if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'chan_level_outputs')) ):
                os.mkdir( os.path.join(output_path,'time_freq',dkey,'chan_level_outputs') )
            
            for sub in subid_list:
                    
                for epoch in ['cue']: # ['cue', 'feed']: # ['cue', 'stim', 'feed', 'resp']
                    
                    epch = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{sub}_task-Quantum_{epoch}_eeg-epo.fif"))
                    epch.info['bads']=[] # make sure no channels are marked as bad
                    epch.drop_bad() # MAYBE DELETE ???
                    tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                    times = tfr.times.round(2)
                    freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                    
                    # add state derivative and some other stuff in case we want it
                    cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                    sE = np.asarray(cur_df['pSpP_sE'])
                    cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                    cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                    sE_c = sE - 0.5
                    switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                    sE_switch = np.zeros(len(cur_df))
                    sE_switch[switch_indices] = 1
                    cur_df['pSpP_sE_switch'] = sE_switch
                    cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                    cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                    # add uncertainty wieghted task infernece error
                    # err2 = np.where(err==0, -1, err)
                    # taskIe_11 = abs(np.array(tE)-0.5)*err2 # error is -1/0 correct, +1 incorrect
                    err = np.array(cur_df['task_accuracy'])
                    err2 = np.where(err==0, -1, err)
                    cur_df['pSpP_UwE'] = abs(np.array(cur_df['pSpP_tE'])-0.5)*err2 # error is -1/0 correct, +1 incorrect
                    
                    model_est_correct =  cur_df.pSpP_tE.round() == cur_df.task_performed_code
                    # mec_adj = np.asarray(np.where(model_est_correct[:-1]==True,1,0))+np.asarray(np.where(model_est_correct[1:]==True,1,0)) # ==2 means both usable
                    # mec_adj = np.where(mec_adj==2, 1, 0)
                    # cur_df['MEC_adj'] = np.concat([ [np.nan],mec_adj ])
                    cur_df['MEC_adj'] = np.asarray(np.where(model_est_correct==True,1,0))
                    
                    cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next','pSpP_sD_prospective','pSpP_UwE','MEC_adj']]
                    # -- load epoch file
                    tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                    tfr.metadata = tfr_meta
                    
                    # datetime object containing current date and time
                    now = datetime.now()
                    print("starting time: ", now) # dd/mm/YY H:M:S
                    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
                    print("date and time =", dt_string)

                    print('-------')
                    print((f"running DECODING for subject {sub} and epoch {epoch}"))
                    print('-------')
                    
                    for to_predict in ["state"]: #, "jointP", "state", "color", "task", "entropy"]:
                        print("   running probabalistic decoding with ", to_predict)
                        
                        
                        if to_predict != "jointP":
                            #### load data and model outputs
                            if to_predict == "state":
                                Y = tfr.metadata.pSpP_sE.values
                            elif to_predict == "stateContrast":
                                Y = tfr.metadata.pSpP_sE.values
                                task_accuracy = tfr.metadata.task_accuracy.values
                                state_switch = tfr.metadata.pSpP_sE_switch.values
                            elif to_predict == "task":
                                Y = tfr.metadata.pSpP_tE.values
                            elif to_predict == "color":
                                Y = tfr.metadata.pSpP_cE.values
                            elif to_predict == "entropy":
                                Y = tfr.metadata.pSpP_entropy.values
                            if to_predict != "entropy":
                                Y = np.where(Y<.05, (Y + ((1/len(Y))/2)), Y) # avoid 0
                                Y = np.where(Y>.95, (Y - ((1/len(Y))/2)), Y) # avoid 1
                                Y = np.log(Y / (1-Y))
                        else:
                            # JOINT P 
                            p_s = tfr.metadata.pSpP_sE.values  
                            p_c = tfr.metadata.pSpP_cE.values 
                            jointP = np.stack([(1 - p_s) * (1 - p_c), (1 - p_s) * p_c, p_s * (1 - p_c), p_s * p_c ], axis=1)
                            Y = np.argmax(jointP, axis=1)  #take the max
                            Y = Y.astype(int)

                        # get adjacent channels
                        adj, names = mne.channels.find_ch_adjacency(epch.info, 'eeg')
                        
                        for mec_subset in [False,True]:
                            if to_predict == "state":
                                Y = tfr.metadata.pSpP_sE.values
                            meta_df = tfr.metadata
                            tfr_data = tfr.data 
                            
                            if mec_subset:
                                mec_txt = "_MEC"
                                if to_predict == "jointP":
                                    jointP = jointP[meta_df['MEC_adj']==1]
                                Y = Y[meta_df['MEC_adj']==1]
                                tfr_data = tfr_data[meta_df['MEC_adj']==1, :, :, :]
                                meta_df = meta_df[meta_df['MEC_adj']==1]
                            else:
                                mec_txt = ""
                                
                            if to_predict == 'state':
                                # equalize state counts
                                trials_to_keep = []
                                for blk in np.unique(meta_df.block):
                                    tmp = np.round(Y[meta_df.block == blk])
                                    num_trls = len(Y[meta_df.block == blk])
                                    blk_inds = np.ones(len(tmp))
                                    # if difference in conditions greater than 2, drop some trials
                                    removing_inds = True
                                    if (tmp.sum() - (num_trls/2)) > 2: 
                                        # more 1s than 0s
                                        diff_val = int(np.abs( (tmp.sum() - (num_trls/2)) ))
                                        inds = np.where(tmp==1)[0]
                                        inds_to_remove = inds[:diff_val]
                                    elif ((num_trls/2) - tmp.sum()) > 2: 
                                        # more 0s than 1s
                                        diff_val = int(np.abs( ((num_trls/2) - tmp.sum()) ))
                                        inds = np.where(tmp==0)[0]
                                        inds_to_remove = inds[:diff_val]
                                    else:
                                        removing_inds = False
                                    if removing_inds:
                                        blk_inds[inds_to_remove] = 0
                                    trials_to_keep.append(blk_inds)
                                subset_keep = np.concat(trials_to_keep)
                                # reduce Y and tfr
                                Y = Y[subset_keep.astype(bool)]
                                meta_df = meta_df[subset_keep.astype(bool)]
                                tfr_data = tfr_data[subset_keep.astype(bool)]
                            
                            input_lists = []
                            neigh_chan_names = []
                            for k in range(len(names)):
                                neigh_idx = np.where(adj[k, :].toarray().ravel())[0]
                                # now set up inputs based on searchlight
                                center_name = names[k]
                                center_idx = k
                                adjacent_names = [names[i] for i in neigh_idx]
                                adjacent_idxs = [int(i) for i in neigh_idx]
                                #Y = Y
                                #meta_df = meta_df
                                #print(np.asarray([k]))
                                #print(np.asarray(adjacent_idxs))
                                chan_idxs = np.concatenate( [np.asarray(adjacent_idxs), np.asarray([k])] )
                                tfr_data_full = tfr_data[:,chan_idxs,:,:] # tfr dims: [0] trial by [1] chn by [2] freq by [3] time
                                input_lists.append([center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_df, tfr_data_full]) # [center_name, center_idx, adjacent_names, adjacent_idxs, Y, meta_data, tfr_data]
                                neigh_chan_names.append(adjacent_names)
                            #print(input_lists[0])
                            #print(neigh_chan_names)
                            #names_df = pd.DataFrame({'center_chan_name':names, 'adjacent_chan_names':neigh_chan_names})
                            #names_df.to_csv(output_path+'/time_freq/1HzCopy/chan_level_outputs/adjacency-names_info.csv')
                            
                            if np.any(np.isnan(Y)):
                                print("crashing script bc there are still some nan")
                                "c"+2
                            
                            
                            print("start time:-", datetime.now())
                            
                            for ch, input_list in enumerate(input_lists):
                                print("running searchlight on channel ", ch, " started at ", datetime.now())
                                
                                if to_predict != "jointP":
                                    # note, decoding with +/- 2 sample points (~ +/- 4ms window), which gives (num_chans_in_sphere * 5) features
                                    # ---- using joblib
                                    results = Parallel(n_jobs=num_cores, verbose=2)( delayed(searchlight_prediction_parallel)(i, input_list, num_permutations=num_perms) for i in range(len(tfr.times)) )
                                    # results keys: 't', 'trial_prob', (optional) 'alpha025', alpha05
                                    
                                    if to_predict != "stateContrast": 
                                        # -- reformat results
                                        c_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        for t in np.arange(len(results)):
                                            c_trial_prob[:,t] = results[t]['trial_prob']
                                        if num_perms <= 1:
                                            np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'), c_trial_prob)
                                        else:
                                            np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__r__{num_permutations}permutations.npy'), c_trial_prob)
                                    else:
                                        # if running state contrast, we need to group performance by accuracy and switch
                                        # -- reformat results
                                        correct_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        incorrect_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        repeat_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        switch_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        CminusI_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        RminusS_trial_prob = np.zeros((tfr_data.shape[2], len(results))) # c_trial_prob dims: freq x time
                                        for t in np.arange(len(results)):
                                            # -- now split by task accuracy before correlating
                                            tmp_correct = results[t]['trial_predict'][(task_accuracy==1),:]
                                            tmp_incorrect = results[t]['trial_predict'][(task_accuracy==0),:]
                                            for f in range(tfr_data.shape[2]):
                                                correct_trial_prob[f,t] = np.corrcoef(tmp_correct[:,f], Y[(task_accuracy==1)])[0,1]
                                                incorrect_trial_prob[f,t] = np.corrcoef(tmp_incorrect[:,f], Y[(task_accuracy==0)])[0,1]
                                                CminusI_trial_prob[f,t] = correct_trial_prob[f,t] - incorrect_trial_prob[f,t]
                                            # -- now split by state switch before correlating
                                            tmp_repeat = results[t]['trial_predict'][(state_switch==0),:]
                                            tmp_switch = results[t]['trial_predict'][(state_switch==1),:]
                                            for f in range(tfr_data.shape[2]):
                                                repeat_trial_prob[f,t] = np.corrcoef(tmp_repeat[:,f], Y[(state_switch==0)])[0,1]
                                                switch_trial_prob[f,t] = np.corrcoef(tmp_switch[:,f], Y[(state_switch==1)])[0,1]
                                                RminusS_trial_prob[f,t] = repeat_trial_prob[f,t] - switch_trial_prob[f,t]
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-correct__r.npy'), correct_trial_prob)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-incorrect__r.npy'), incorrect_trial_prob)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-repeat__r.npy'), repeat_trial_prob)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-switch__r.npy'), switch_trial_prob)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-CminusI__r.npy'), CminusI_trial_prob)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-RminusS__r.npy'), RminusS_trial_prob)
                                        
                                else:
                                    results = Parallel(n_jobs=num_cores, verbose=2)( delayed(searchlight_JPprediction_parallel)(i, input_list, jointP, num_permutations=num_perms) for i in range(len(tfr.times)) )
                                    # results keys: 't', 'accuracy', 'loss', kl_divergence', (optional) 'alpha025', alpha05
                                    # -- reformat results
                                    c_accuracy = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                    c_loss = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                    c_klDiv = np.zeros((tfr_data.shape[2], len(results))) # dims: freq x time
                                    for t in np.arange(len(results)):
                                        c_accuracy[:,t] = results[t]['accuracy']
                                        c_loss[:,t] = results[t]['log_loss']
                                        c_klDiv[:,t] = results[t]['kl_divergence']
                                    if num_perms <= 1:
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'), c_accuracy)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__loss.npy'), c_loss)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__kld.npy'), c_klDiv)
                                    else:
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy__{num_permutations}permutations.npy'), c_accuracy)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__loss__{num_permutations}permutations.npy'), c_loss)
                                        np.save((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__kld__{num_permutations}permutations.npy'), c_klDiv)
                                        
                            print("finish time:-", datetime.now())
                            
                            if to_predict != "jointP":
                                print("saving out full results...")
                                
                                if to_predict != "stateContrast":
                                    tfr_avg = tfr.copy().average()
                                    results = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3]))
                                    for ch in range(tfr.data.shape[1]):
                                        c_trial_prob = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                                        results[ch, :, :] = c_trial_prob # order was freq by time
                                    # -- save full matrix (no downsample) so that we can access later if we want
                                    np.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'), results)
                                    tfr_avg.data = results # save results into the data field
                                    tfr_avg.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+mec_txt+'_tfr_results.h5'), overwrite=True)
                                    
                                else:
                                    for cont in ['correct','incorrect','repeat','switch','CminusI','RminusS']:
                                        tfr_avg = tfr.copy().average()
                                        results = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3]))
                                        for ch in range(tfr.data.shape[1]):
                                            c_trial_prob = np.load( (output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'__epoch-'+epoch+'__'+to_predict+'-'+cont+'__r.npy') )
                                            results[ch, :, :] = c_trial_prob # order was freq by time
                                        # -- save full matrix (no downsample) so that we can access later if we want
                                        np.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+'-'+cont+'__r.npy'), results)
                                        tfr_avg.data = results # save results into the data field
                                        tfr_avg.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+'-'+cont+'_tfr_results.h5'), overwrite=True)
                                        
                            
                            else:
                                print("saving out full results...")
                                tfr_avg = tfr.copy().average()
                                results = np.zeros((tfr.data.shape[1], tfr.data.shape[2], tfr.data.shape[3]))
                                for ch in range(tfr.data.shape[1]):
                                    c_trial_prob = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'))
                                    results[ch, :, :] = c_trial_prob # order was freq by time
                                # -- save full matrix (no downsample) so that we can access later if we want
                                np.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'), results)
                                tfr_avg.data = results # save results into the data field
                                tfr_avg.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+mec_txt+'_tfr_results.h5'), overwrite=True)
                                
    
    if args.compare_JP_n_H:
        # ---- generate subject list for group stats
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        
        for dkey in ['1HzCopy','OrigData']:
                
            for epoch in ['cue','feed']: # ['cue', 'stim', 'feed', 'resp']:
                # -- load one subj tfr for plots
                tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[0]}_epoch-{epoch}__tfr.h5"))
                freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                #times = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-512Hz.npy'))
                times = tfr.times.round(2)
                
                # -- create an array to fill in later
                JP_maps = np.ones((tfr.shape[2], tfr.shape[3], len(subid_list))) * np.nan # dims: freq x time x subject
                H_maps = np.ones((tfr.shape[2], tfr.shape[3], len(subid_list))) * np.nan # dims: freq x time x subject
                #r_chance = np.ones((len(subid_list), tfr.shape[2], tfr.shape[3])) * np.nan # dims: freq x time x subject
                
                for idx, sub in enumerate(subid_list):
                    c_JP = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP__accuracy.npy')) # jointP decoding
                    c_H = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__entropy__r.npy')) # entropy decoding
                    c_JP = c_JP - 0.25 # subtract chance level, now - below chance, + above chance
                    
                    # # normalize H and JP so they are on same scale for comparison
                    # c_JPz = (c_JPz - np.nanmean(c_JPz)) / np.std(c_JPz)
                    # c_Hz = (c_Hz - np.nanmean(c_Hz)) / np.std(c_Hz)
                    
                    JP_maps[:, :, idx] = c_JP
                    H_maps[:, :, idx] = c_H
                    
                # ---- loop through each freq and time
                #group_stats = np.ones((tfr.shape[2], tfr.shape[3], 2)) * np.nan # dims: freq x time x t=0|p=1
                r_stats = np.ones((tfr.shape[2], tfr.shape[3])) # dims: freq x time
                for f in range(len(freqs)):
                    for t in range(len(times)):
                        #group_stats[f,t,0], group_stats[f,t,1] = ttest_rel(sample1, sample2) #0=t, 1=p
                        r_stats = H_maps.std(axis=2) #np.corrcoef(JP_maps[f,t,:], H_maps[f,t,:])[0,1]
                        
                # ---- make group stats plots
                plot_df = pd.DataFrame(r_stats, index=np.round(freqs,2), columns=times)
                ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm", vmin=-0.2, vmax=0.2, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                ax.invert_yaxis()
                plt.xlabel("time point")
                plt.ylabel("frequency bin")
                plt.title("Group Stats - correlation coefficients")
                plt.show()
                plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__JPcH__r__plot.png'))
                plt.close()
                
                        
    
    if args.ttest:
        
        # ---- generate subject list for group stats
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        
        # ---- load group files
        if not(args.searchlight):
            for dkey in ['1HzCopy']:
                
                for epoch in ['cue','feed']: # ['cue', 'stim', 'feed', 'resp']:
                    
                    for mec_subset in [False,True]:
                        if mec_subset:
                            mec_txt = "_MEC"
                            temp_arr = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+subid_list[1]+'__epoch-'+epoch+'__task'+mec_txt+'__r.npy'))
                        else:
                            mec_txt = ""
                            temp_arr = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+subid_list[1]+'__epoch-'+epoch+'__task'+mec_txt+'__r.npy'))
                        
                        
                        # -- load one subj tfr for plots
                        tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[1]}_epoch-{epoch}__tfr.h5"))
                        freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                        #times = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-512Hz.npy'))
                        times = tfr.times.round(2)
                        
                        # vertical line details
                        if epoch=='cue':
                            onset_pts = [0, 1.5]
                            offset_pts = [1.0]
                        else:
                            onset_pts = [0]
                            offset_pts = [1.25]
                        
                        for to_predict in ["task", "color", "state", "entropy", "jointP"]: #, "task", "color", "state", "entropy", "jointP"]:  # entropy [args.to_predict]. "jointP-derivative"
                            
                            if to_predict != "stateContrast":
                                sub_conds = [""]
                            else:
                                sub_conds = ["correct","incorrect","repeat","switch","CminusI","RminusS"]
                            
                            for sc in sub_conds:
                                # -- create an array to fill in later
                                r_maps = np.ones((temp_arr.shape[0], temp_arr.shape[1], len(subid_list))) * np.nan # dims: sub x freq x time
                                r_maps_clust = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                #r_chance = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                
                                jpd_state_switch = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                jpd_state_repeat = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                jpd_state_SmR = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                jpd_color_switch = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                jpd_color_repeat = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time
                                jpd_color_SmR = np.ones((len(subid_list), temp_arr.shape[0], temp_arr.shape[1])) * np.nan # dims: sub x freq x time

                                
                                print('-------')
                                print("loading in full results to generate plots...")
                                print('-------')
                                for idx, sub in enumerate(subid_list):
                                    # c_trial_prob = [freq, time, permutation_num]
                                    if "jointP" not in to_predict:
                                        if to_predict != "stateContrast":
                                            #print("loading subject ",sub)
                                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                                            #print(np.any(np.isnan(c_trial_prob)))
                                        else:
                                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r.npy'))
                                        c_popmean = 0
                                        # plotting vars
                                        c_vmin = -.25
                                        c_vmax = .25
                                        c_center = 0
                                        
                                        c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                                        r_maps[:, :, idx] = c_trial_prob # dims:  freq x time x subject
                                        r_maps_clust[idx, :, :] = c_trial_prob - c_popmean # dims:  subject x freq x time
                                        
                                    else:
                                        if "derivative" not in to_predict:
                                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'))
                                            c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                                            r_maps[:, :, idx] = c_trial_prob # dims:  freq x time x subject
                                            # try:
                                            #     c_chance = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__chance.npy'))
                                            #     c_popmean_mat = c_chance
                                            #     r_maps_clust[idx, :, :] = c_trial_prob - c_popmean_mat # dims:  subject x freq x time
                                            #     c_center = np.nanmean(c_chance) # using average chance value from bootstrapping #.25
                                            #     #r_chance[idx, :, :] = c_popmean_mat # dims:  subject x freq x time
                                            # except:
                                            #     c_popmean = 0.25 # 0.25 # chance level
                                            #     r_maps_clust[idx, :, :] = c_trial_prob - c_popmean # dims:  subject x freq x time
                                            #     c_center = 0.25 # chance level
                                                
                                            c_popmean = 0.25 # 0.25 # chance level
                                            r_maps_clust[idx, :, :] = c_trial_prob - c_popmean # dims:  subject x freq x time
                                            c_center = 0.25 # chance level
                                            # plotting vars
                                            c_vmin = c_center - 0.1
                                            c_vmax = c_center + 0.1
                                        else: #jointP_derivative
                                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP_derivative.npy')) #[trial x freq x time]
                                            
                                            tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                                            # add state derivative and some other stuff in case we want it
                                            cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                                            sE = np.asarray(cur_df['pSpP_sE'])
                                            cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                                            cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                                            sE_c = sE - 0.5
                                            switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                                            sE_switch = np.zeros(len(cur_df))
                                            sE_switch[switch_indices] = 1
                                            cur_df['pSpP_sE_switch'] = sE_switch
                                            cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                                            cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                                            # add uncertainty wieghted task infernece error
                                            # err2 = np.where(err==0, -1, err)
                                            # taskIe_11 = abs(np.array(tE)-0.5)*err2 # error is -1/0 correct, +1 incorrect
                                            err = np.array(cur_df['task_accuracy'])
                                            err2 = np.where(err==0, -1, err)
                                            cur_df['pSpP_UwE'] = abs(np.array(cur_df['pSpP_tE'])-0.5)*err2 # error is -1/0 correct, +1 incorrect
                                            
                                            color_switch = np.asarray(cur_df['color_switch'])
                                            cur_df['color_switch_prev'] = np.concatenate([np.asarray([0]), color_switch[:-1]])
                                            cur_df['color_switch_next'] = np.concatenate([color_switch[1:], np.asarray([0])])
                                            
                                            cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next','pSpP_sD_prospective','pSpP_UwE','color_switch_prev','color_switch_next']]
                                            # -- load epoch file
                                            tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                                            tfr.metadata = tfr_meta
                                            
                                            # -- split by state switch for comparison of change in KLD(symmetric)
                                            if epoch == 'cue':
                                                state_switch = tfr.metadata.pSpP_sE_switch.values
                                            if epoch == 'feed':
                                                state_switch = tfr.metadata.pSpP_sE_switch_next.values
                                            jpd_state_switch[idx,:,:] = np.nanmean(c_trial_prob[(state_switch==1),:,:], axis=0)
                                            jpd_state_repeat[idx,:,:] = np.nanmean(c_trial_prob[(state_switch==0),:,:], axis=0)
                                            jpd_state_SmR[idx,:,:] = jpd_state_switch[idx,:,:] - jpd_state_repeat[idx,:,:]
                                            # -- split by color switch (w/in state repeat) for comparison of change in KLD(symmetric)
                                            if epoch == 'cue':
                                                color_switch = tfr.metadata.color_switch.values
                                            if epoch == 'feed':
                                                color_switch = tfr.metadata.color_switch_next.values
                                            jpd_color_switch[idx,:,:] = np.nanmean(c_trial_prob[((state_switch==0)&(color_switch==1)),:,:], axis=0)
                                            jpd_color_repeat[idx,:,:] = np.nanmean(c_trial_prob[((state_switch==0)&(color_switch==0)),:,:], axis=0)
                                            jpd_color_SmR[idx,:,:] = jpd_color_switch[idx,:,:] - jpd_color_repeat[idx,:,:]
                                            
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-stateSwitch__dist.npy'), jpd_state_switch[idx,:,:])
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-stateRepeat__dist.npy'), jpd_state_repeat[idx,:,:])
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-stateSmR__dist.npy'), jpd_state_SmR[idx,:,:])
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-colorSwitch__dist.npy'), jpd_color_switch[idx,:,:])
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-colorRepeat__dist.npy'), jpd_color_repeat[idx,:,:])
                                            np.save((output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-colorSmR__dist.npy'), jpd_color_SmR[idx,:,:])
                                            
                                            # jpd_dict = {'stateSwitch':jpd_state_switch[idx,:,:], 'stateRepeat':jpd_state_repeat[idx,:,:], 'stateSmR':jpd_state_SmR[idx,:,:], 
                                            #             'colorSwitch':jpd_color_switch[idx,:,:], 'colorRepeat':jpd_color_repeat[idx,:,:], 'colorSmR':jpd_color_SmR[idx,:,:]}
                                            # for sc in jpd_dict.keys():
                                            #     plot_df = pd.DataFrame(jpd_dict[sc], index=np.round(freqs,2), columns=times)
                                            #     ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm") # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                            #     ax.invert_yaxis()
                                            #     for on in onset_pts:
                                            #         ax.axvline(x=np.where(times == on)[0], color='black', linewidth=1, linestyle='--') # 
                                            #     for off in offset_pts:
                                            #         ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                            #     plt.xlabel("time point")
                                            #     plt.ylabel("frequency bin")
                                            #     plt.title("Group Stats - jensen shannon divergence (distance) values")
                                            #     plt.show()
                                            #     plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-'+sc+'__dist__plot.png'))
                                            #     plt.close()
                                            

                                if "derivative" not in to_predict:    
                                    # ---- get cluster mask for XX
                                    # M2 = np.ones((len(subid_list), tfr.shape[2], tfr.shape[3])) * c_popmean # set up as all 0 to see if values differ from 0 ... dims are: [sub, freq, time]
                                    # mask, mat = matrix_permutation(r_maps_clust, M2, threshold=1.96, p=0.05, ttest=True) # pretty sure mask==1 is sig.
                                    n_permutations = 10000 #10000
                                    threshold_tfce = dict(start=0, step=0.2)
                                    if to_predict != "stateContrast":
                                        c_tail = 1
                                    else:
                                        c_tail = 0
                                    t_tfce, c, p_tfce, _ = permutation_cluster_1samp_test(
                                                                                            r_maps_clust,
                                                                                            n_jobs=50,
                                                                                            threshold=threshold_tfce,
                                                                                            tail=c_tail,
                                                                                            adjacency=None,
                                                                                            n_permutations=n_permutations,
                                                                                            out_type="mask",
                                                                                        )
                                    print("min ", p_tfce.min())
                                    print("max ", p_tfce.max())
                                    usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                                    c = np.asarray(c)
                                    mask = c[usable_c,:,:]
                                    print(mask.shape)
                                    if p_tfce.min() > 0.05:
                                        mask = np.zeros((tfr.shape[2], tfr.shape[3]))
                                    else:
                                        mask = np.sum( mask, axis=0) # True=1, False=0
                                        mask = np.where(mask>0, 1, 0)
                                    
                                    if to_predict != "jointP":  
                                        # ---- loop through each freq and time
                                        r_group_stats = np.ones((tfr.shape[2], tfr.shape[3], 2)) * np.nan # dims: freq x time x t=0|p=1
                                        for f in range(len(freqs)):
                                            for t in range(len(times)):
                                                r_group_stats[f,t,0], r_group_stats[f,t,1] = stats.ttest_1samp(np.asarray(r_maps[f,t,:]), popmean=c_popmean, nan_policy='omit')
                                        # print("saving out group averaged files for ", to_predict," and ", epoch," now")
                                        # np.save(os.path.join(output_path,'time_freq',dkey,'decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{to_predict}__tvals.npy"), r_group_stats[:,:,0])
                                        # np.save(os.path.join(output_path,'time_freq',dkey,'decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{to_predict}__pvals.npy"), r_group_stats[:,:,1])
                                    else:
                                        # ---- loop through each freq and time
                                        r_group_stats = np.ones((tfr.shape[2], tfr.shape[3], 2)) * np.nan # dims: freq x time x t=0|p=1
                                        for f in range(len(freqs)):
                                            for t in range(len(times)):
                                                r_group_stats[f,t,0], r_group_stats[f,t,1] = stats.ttest_1samp(np.asarray(r_maps_clust[:,f,t]), popmean=0, nan_policy='omit') 
                                                #r_group_stats[f,t,0], r_group_stats[f,t,1] = stats.ttest_1samp(np.asarray(r_maps[f,t,:]), popmean=c_popmean_mat[f,t], nan_policy='omit')
                                        
                                    # -- save out mask details real quick for troubleshooting
                                    plot_df = pd.DataFrame(mask, index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="icefire", vmin=-1, vmax=1, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - T-values")
                                    plt.show()
                                    if to_predict != "stateContrast":
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__clustmask2__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__clustmask2__plot.png'))
                                    plt.close()
                                    
                                    # ---- make group stats plots
                                    plot_df = pd.DataFrame(r_group_stats[:,:,0], index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm", vmin=-3, vmax=3, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - T-values")
                                    plt.show()
                                    if to_predict != "stateContrast":
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__tvalue__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__tvalue__plot.png'))
                                    plt.close()
                                    # do version with masked data to show only sig cluster ... icefire
                                    plot_df = pd.DataFrame(r_group_stats[:,:,0]*mask, index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm", vmin=-3, vmax=3, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    for on in onset_pts:
                                        ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--') # 
                                    for off in offset_pts:
                                        ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                    # highlight=[(.0, 1.0), (1.5, 2.75)] # cue screen, probe screen
                                    # for hl in highlight:
                                    #     # Add shading with axvspan (using seconds for the time unit)
                                    #     ax.axvspan(hl[0], hl[1], color='white', alpha=0.25, label='Time Window')
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - T-values")
                                    plt.show()
                                    if to_predict != "stateContrast":
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__tvalue-masked__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__tvalue-masked__plot.png'))
                                    plt.close()
                                    
                                    
                                    plot_df2 = pd.DataFrame(r_group_stats[:,:,1], index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df2, xticklabels=51, yticklabels=1, cmap="coolwarm_r", vmin=0, vmax=.1, center=0.05) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - P-values")
                                    plt.show()
                                    if to_predict != "stateContrast":
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__pvalue__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__pvalue__plot.png'))
                                    plt.close()
                                    
                                    plot_df3 = pd.DataFrame(np.nanmean(r_maps, axis=2), index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df3, xticklabels=51, yticklabels=1, cmap="coolwarm", center=c_center, vmin=c_vmin, vmax=c_vmax) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - correlation (r) values")
                                    plt.show()
                                    if to_predict != "jointP":
                                        if to_predict != "stateContrast":
                                            plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__r__plot.png'))
                                        else:
                                            plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy__plot.png'))
                                    plt.close()
                                    # do version with masked data to show only sig cluster
                                    plot_df3 = pd.DataFrame(np.nanmean(r_maps, axis=2), index=np.round(freqs,2), columns=times)
                                    ax = sns.heatmap(plot_df3, mask=mask, xticklabels=51, yticklabels=1, cmap="coolwarm", center=c_center, vmin=c_vmin, vmax=c_vmax) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    ax.invert_yaxis()
                                    plt.xlabel("time point")
                                    plt.ylabel("frequency bin")
                                    plt.title("Group Stats - correlation (r) values")
                                    plt.show()
                                    if to_predict != "jointP":
                                        if to_predict != "stateContrast":
                                            plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__r-masked__plot.png'))
                                        else:
                                            plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r-masked__plot.png'))
                                    else:
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy-masked__plot.png'))
                                    plt.close()
                                    
                                    # # subect level plots all in one figure for quick glean of results
                                    # num_rows = 8
                                    # num_cols = 5
                                    # fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, sharex=True, sharey=True, figsize=(10*num_rows, 5*num_cols))
                                    # s_count = 0
                                    # for rr in range(num_rows):
                                    #     for cc in range(num_cols):
                                    #         if s_count < len(subid_list):
                                    #             tmp_df = pd.DataFrame(r_maps[:,:,s_count], index=np.round(freqs,2), columns=times)
                                    #             sns.heatmap(tmp_df, xticklabels=51, yticklabels=1, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center, ax=ax[rr][cc]) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                    #             #ax[rr][cc].set_xlabel("time point")
                                    #             #ax[rr][cc].set_ylabel("frequency bin")
                                    #             ax[rr][cc].set_title(subid_list[s_count])
                                    #             ax[rr][cc].invert_yaxis()
                                    #             s_count += 1
                                    # plt.xlabel("time point")
                                    # plt.ylabel("frequency bin")
                                    # plt.title("Group Stats - correlation (r) values")
                                    # plt.tight_layout()
                                    # plt.show()
                                    # if to_predict != "jointP":
                                    #     if to_predict != "stateContrast":
                                    #         plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats-'+str(len(subid_list))+'subjs__epoch-'+epoch+'__'+to_predict+mec_txt+'__r__plot.png'))
                                    #     else:
                                    #         plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats-'+str(len(subid_list))+'subjs__epoch-'+epoch+'__'+to_predict+'-'+sc+'__r__plot.png'))
                                    # else:
                                    #     plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy__plot.png'))
                                    # plt.close()
                                
                                
                                else:
                                    # jpd_dict = {'stateSwitch':jpd_state_switch, 'stateRepeat':jpd_state_repeat, 'stateSmR':jpd_state_SmR, 
                                    #             'colorSwitch':jpd_color_switch, 'colorRepeat':jpd_color_repeat, 'colorSmR':jpd_color_SmR}
                                    jpd_dict = {'stateSmR':jpd_state_SmR, 
                                                'colorSmR':jpd_color_SmR}
                                    for sc in jpd_dict.keys():
                                        # ---- get cluster mask for XX
                                        n_permutations = 10000 #10000
                                        threshold_tfce = dict(start=0, step=0.2)
                                        c_tail = 0
                                        t_tfce, c, p_tfce, _ = permutation_cluster_1samp_test(
                                                                                                jpd_dict[sc][1:,:,:],
                                                                                                n_jobs=50,
                                                                                                threshold=threshold_tfce,
                                                                                                tail=c_tail,
                                                                                                adjacency=None,
                                                                                                n_permutations=n_permutations,
                                                                                                out_type="mask",
                                                                                            )
                                        print("min ", p_tfce.min())
                                        print("max ", p_tfce.max())
                                        usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                                        c = np.asarray(c)
                                        mask = c[usable_c,:,:]
                                        print(mask.shape)
                                        if p_tfce.min() > 0.05:
                                            mask = np.zeros((tfr.shape[2], tfr.shape[3]))
                                        else:
                                            mask = np.sum( mask, axis=0) # True=1, False=0
                                            mask = np.where(mask>0, 1, 0)
                                        
                                        
                                        # ---- loop through each freq and time
                                        group_stats = np.ones((tfr.shape[2], tfr.shape[3], 2)) * np.nan # dims: freq x time x t=0|p=1
                                        for f in range(len(freqs)):
                                            for t in range(len(times)):
                                                group_stats[f,t,0], group_stats[f,t,1] = stats.ttest_1samp(np.asarray(jpd_dict[sc][:,f,t]), popmean=0, nan_policy='omit') 
                                        
                                        
                                        # # ---- make group stats plots
                                        # plot_df = pd.DataFrame(np.nanmean(jpd_dict[sc], axis=0), index=np.round(freqs,2), columns=times)
                                        # ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm") # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                        # ax.invert_yaxis()
                                        # for on in onset_pts:
                                        #     ax.axvline(x=np.where(times == on)[0], color='black', linewidth=1, linestyle='--') # 
                                        # for off in offset_pts:
                                        #     ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                        # plt.xlabel("time point")
                                        # plt.ylabel("frequency bin")
                                        # plt.title("Group Stats - jensen shannon divergence (distance) values")
                                        # plt.show()
                                        # plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'-'+sc+'__dist__plot.png'))
                                        # plt.close()
                                        
                                        # ---- make group stats plots
                                        plot_df = pd.DataFrame(group_stats[:,:,0], index=np.round(freqs,2), columns=times)
                                        ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="coolwarm", vmin=-2, vmax=2, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                        ax.invert_yaxis()
                                        for on in onset_pts:
                                            ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--') # 
                                        for off in offset_pts:
                                            ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                        plt.xlabel("time point")
                                        plt.ylabel("frequency bin")
                                        plt.title("Group Stats - T-values")
                                        plt.show()
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__tvalue__plot.png'))
                                        plt.close()
                                        # do version with masked data to show only sig cluster
                                        plot_df = pd.DataFrame(group_stats[:,:,0]*mask, index=np.round(freqs,2), columns=times)
                                        ax = sns.heatmap(plot_df, xticklabels=51, yticklabels=1, cmap="icefire", vmin=-3, vmax=3, center=0) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                        ax.invert_yaxis()
                                        for on in onset_pts:
                                            ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--') # 
                                        for off in offset_pts:
                                            ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                        plt.xlabel("time point")
                                        plt.ylabel("frequency bin")
                                        plt.title("Group Stats - T-values")
                                        plt.show()
                                        plt.savefig((output_path+'/time_freq/'+dkey+'/decoding_all_chans/GroupStats__epoch-'+epoch+'__'+to_predict+'-'+sc+'__tvalue-masked__plot.png'))
                                        plt.close()
                        
                        
        
        # ---- load group files
        else: # run searchlight ttests
            for dkey in ['1HzCopy','OrigData']:
                
                for epoch in ['cue']: # ['cue', 'stim', 'feed', 'resp']:
                    
                    for mec_subset in [False,True]:
                        if mec_subset:
                            mec_txt = "_MEC"
                            temp_arr = np.load((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+subid_list[0]+'_ch-1_epoch-'+epoch+'__task'+mec_txt+'__r.npy'))
                        else:
                            mec_txt = ""
                            temp_arr = np.load((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+subid_list[0]+'_ch-1_epoch-'+epoch+'__task'+mec_txt+'__r.npy'))
                        
                        epch = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{subid_list[0]}_task-Quantum_{epoch}_eeg-epo.fif"))
                        epch.info['bads']=[] # make sure no channels are marked as bad
                        epch.drop_bad() # MAYBE DELETE ???
                        # -- load one subj tfr for plots
                        tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[0]}_epoch-{epoch}__tfr.h5"))
                        freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                        #times = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-512Hz.npy'))
                        times = tfr.times.round(2)
                        
                        # get adjacent channels
                        adj, names = mne.channels.find_ch_adjacency(epch.info, 'eeg')
                        
                        neigh_chan_names = []
                        for k in range(len(names)):
                            neigh_idx = np.where(adj[k, :].toarray().ravel())[0]
                            # now set up inputs based on searchlight
                            center_name = names[k]
                            center_idx = k
                            adjacent_names = [names[i] for i in neigh_idx]
                            adjacent_idxs = [int(i) for i in neigh_idx]
                            
                            neigh_chan_names.append(adjacent_names)
                        
                        for to_predict in ["state"]: #, "stateContrast", "state", "task", "color", "entropy"]: # [args.to_predict]
                            
                            if to_predict != "stateContrast":
                                sub_conds = [""]
                            else:
                                sub_conds = ["correct","incorrect","repeat","switch","CminusI","RminusS"]
                            
                            for sc in sub_conds:
                                # -- create an array to fill in later
                                r_maps = np.ones((len(names), temp_arr.shape[0], temp_arr.shape[1], len(subid_list))) * np.nan # dims: chn x freq x time x subj
                                
                                print('-------')
                                print("loading in full results to generate plots...")
                                print('-------') 
                                for idx, sub in enumerate(subid_list):
                                    if to_predict != "jointP":
                                        #c_trial_prob = np.load( (output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_epoch-'+epoch+'__'+to_predict+'__r.npy') ) # chan by freq by time
                                        for ch, chan in enumerate(names):
                                            if to_predict != "stateContrast":
                                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                                            else:
                                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+'-'+sc+'__r.npy'))
                                            r_maps[ch, :, :, idx] = c_trial_prob # dims:  chan x freq x time x subject
                                        c_popmean = 0
                                        # plotting vars
                                        c_vmin = -.25
                                        c_vmax = .25
                                        c_center = 0
                                    else:
                                        for ch, chan in enumerate(names):
                                            c_trial_prob = np.load( (output_path+'/time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy') ) # chan by freq by time
                                            r_maps[ch, :, :, idx] = c_trial_prob # dims:  chan x freq x time x subject
                                        c_popmean = 0.25 # chance level
                                        # plotting vars
                                        c_vmin = .15
                                        c_vmax = .35
                                        c_center = 0.25
                                    #r_maps[:, :, :, idx] = c_trial_prob # dims:  chan x freq x time x subject
                                    # for ch, chan in enumerate(names):
                                    #     c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/chan_level_outputs/sub-'+sub+'_ch-'+str(ch)+'_epoch-'+epoch+'__'+to_predict+'__r.npy'))
                                    #     r_maps[ch, :, :, idx] = c_trial_prob # dims:  chan x freq x time x subject
                                    
                                # ---- loop through each freq and time
                                r_group_stats = np.ones((len(names), temp_arr.shape[0], temp_arr.shape[1], 2)) * np.nan # dims: chan x freq x time x t=0|p=1
                                for f in range(len(freqs)):
                                    for t in range(len(times)):
                                        for ch in range(len(names)):
                                            r_group_stats[ch,f,t,0], r_group_stats[ch,f,t,1] = stats.ttest_1samp(np.asarray(r_maps[ch,f,t,:]), popmean=c_popmean, nan_policy='omit')

                                print("saving out group averaged files for ", to_predict," and ", epoch," now")
                                np.save(os.path.join(output_path,'time_freq',dkey,'chan_level_outputs',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{to_predict}{mec_txt}__tvals.npy"), r_group_stats[:,:,:,0])
                                np.save(os.path.join(output_path,'time_freq',dkey,'chan_level_outputs',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{to_predict}{mec_txt}__pvals.npy"), r_group_stats[:,:,:,1])

                                print("saving out group averaged files for ", to_predict," and ", epoch," now")
                                # ---- convert decoding ttests to nii file
                                tfr_pval = tfr.copy().average().copy()
                                tfr_tval = tfr.copy().average().copy()
                                # np.save((output_path+'/time_freq/1HzCopy/chan_level_outputs/GroupAnalysis-'+str(len(subid_list))+'_epoch-'+epoch+'__'+to_predict+'__tvals.npy'), r_group_stats[:,:,:,0])
                                # np.save((output_path+'/time_freq/1HzCopy/chan_level_outputs/GroupAnalysis-'+str(len(subid_list))+'_epoch-'+epoch+'__'+to_predict+'__pvals.npy'), r_group_stats[:,:,:,1])
                                tfr_tval.data = r_group_stats[:,:,:,0]
                                tfr_tval.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/GroupAnalysis-'+str(len(subid_list))+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__tfr_tvals.h5'), overwrite=True)
                                tfr_pval.data = r_group_stats[:,:,:,1]
                                tfr_pval.save((output_path+'/time_freq/'+dkey+'/chan_level_outputs/GroupAnalysis-'+str(len(subid_list))+'_epoch-'+epoch+'__'+to_predict+mec_txt+'__tfr_pvals.h5'), overwrite=True)
                                
                                
                                print('-------')
                                print("generate tfr plots...")
                                print('-------')
                                # make output directory if it doesn't already exist
                                if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'chan_level_outputs','figures')) ):
                                    os.mkdir( os.path.join(os.path.join(output_path,'time_freq',dkey,'chan_level_outputs','figures')) )
                        
                                plot_dict = {'delta': {'fmin':1, 'fmax':3}, 
                                            'theta': {'fmin':3, 'fmax':8}, 
                                            'alpha': {'fmin':8, 'fmax':14}, 
                                            'betaL': {'fmin':14, 'fmax':25}, 
                                            'betaU': {'fmin':25, 'fmax':35}}
                                for time_range in [[-0.500, 0.0],[-0.250, 0.250],[0.0, 0.500],[0.250, 0.750],[0.500, 1.000],[0.750, 1.250],[1.00, 1.500],[1.250, 1.750],[1.500, 2.000]]:
                                    # -- topoplot attempts
                                    #plt.ion()
                                    use_tmin = time_range[0]
                                    use_tmax = time_range[1]
                                    
                                    start_ms = str(np.round(use_tmin*1000,decimals=0))
                                    end_ms = str(np.round(use_tmax*1000,decimals=0))
                                    
                                    for band in plot_dict.keys():
                                        plt.figure()
                                        tfr_tval.plot_topomap(tmin=use_tmin, tmax=use_tmax, fmin=plot_dict[band]['fmin'], fmax=plot_dict[band]['fmax'], ch_type='eeg', vlim=(-3, 3))
                                        plt.title(f" {band} ({plot_dict[band]['fmin']} - {plot_dict[band]['fmax']} Hz))")
                                        plt.savefig(os.path.join(output_path,'time_freq/1HzCopy/chan_level_outputs/figures',(f"{epoch}__{to_predict}__freq-{plot_dict[band]['fmin']}to{plot_dict[band]['fmax']}Hz_time-{start_ms}to{end_ms}__topoplot_tvalues.png"))) # + "/%s_state_model_fit.png" %sub)
                                        plt.close()
                                    
                                    # # -- get channel indices to plot
                                    # if tl_key == 'cue':
                                    #     chans_to_plot = {'left_frontal':['AF7','AF3','F5','F3','FC5','FC3'],
                                    #                 'right_frontal':['AF8','AF4','F6','F4','FC6','FC4'],
                                    #                 'left_parietal':['POz','Oz','PO3','O1'],
                                    #                 'right_parietal':['POz','Oz','PO4','O2']}
                                    # else:
                                    #     chans_to_plot = {'central_frontal':['FCz','Fz','F1','F2','AFz'],
                                    #                 'left_frontal':['AF7','AF3','F5','F3','FC5','FC3'],
                                    #                 'right_frontal':['AF8','AF4','F6','F4','FC6','FC4'],
                                    #                 'left_parietal':['POz','Oz','PO3','O1'],
                                    #                 'right_parietal':['POz','Oz','PO4','O2']}
                                    # channel_list = list(tfr_avg.ch_names)
                                    # print(channel_list)
                                    # # pull out tvalue dim
                                    # tvals_results = np.squeeze(stats_results[0,:,:,:])
                                    # print("t-value shape: ", tvals_results.shape)
                                    # # pull out pvalue dim
                                    # pvals_results = np.squeeze(stats_results[1,:,:,:])
                                    # print("p-value shape: ", pvals_results.shape)

                                    # for cur_key in chans_to_plot.keys():
                                    #     cur_chans = chans_to_plot[cur_key]
                                    #     cur_chan_idxs = []
                                    #     for cur_chan in cur_chans: 
                                    #         cur_chan_idxs.append(channel_list.index(cur_chan))
                                    #     chan_array = np.asarray(cur_chan_idxs)
                                    #     # -- plot T-VALUES
                                    #     task_accdf = pd.DataFrame(data = np.mean(tvals_results[chan_array,:,:],axis=0), index = np.round(tfr.freqs,2), columns = np.round(tfr.times,3)) 
                                    #     task_accdf.to_csv(os.path.join(output_path,'time_freq',(tl_key+'__'+reg+'__chans-'+cur_key+'__df-tvals.csv')))
                                    #     plt.figure()
                                    #     plt.title(cur_key)
                                    #     ax = sns.heatmap(task_accdf, cmap='coolwarm', center=0, xticklabels = 4, yticklabels = 9, vmin=-3, vmax=3) #, mask = task_accdf>.05)
                                    #     ax.invert_yaxis()
                                    #     #ax.set_xticks([31,82,134,185])
                                    #     #ax.set_xticklabels([-0.5, 0, 0.5, 1.5], rotation = 0)
                                    #     plt.tight_layout()
                                    #     plt.plot()
                                    #     plt.savefig(os.path.join(output_path,'time_freq',(tl_key+"__"+reg+'__chans-'+cur_key+"__tvalues.png"))) # + "/%s_state_model_fit.png" %sub)
                                    #     plt.close()
                                    #     # plot P-VALUES
                                    #     task_accdf = pd.DataFrame(data = np.mean(pvals_results[chan_array,:,:], axis=0), index = np.round(tfr.freqs,2), columns = np.round(tfr.times,3)) 
                                    #     task_accdf.to_csv(os.path.join(output_path,'time_freq',(tl_key+'__'+reg+'__chans-'+cur_key+'__df-pvals.csv')))
                                    #     plt.figure()
                                    #     ax = sns.heatmap(task_accdf, cmap='RdGy', center=0.05, xticklabels = 4, yticklabels = 3, vmin=-3, vmax=3) #, mask = task_accdf>.05)
                                    #     ax.invert_yaxis()
                                    #     #ax.set_xticks([31,82,134,185])
                                    #     #ax.set_xticklabels([-0.5, 0, 0.5, 1.5], rotation = 0)
                                    #     plt.tight_layout()
                                    #     plt.plot()
                                    #     plt.savefig(os.path.join(output_path,'time_freq',(tl_key+"__"+reg+'__chans-'+cur_key+"__pvalues.png"))) # + "/%s_state_model_fit.png" %sub)
                                    #     plt.close() 





if args.run_crosstemporal_decoding:
    from decoding_functions import crosstemporal_decoding_JPprediction_parallel, crosstemporal_decoding_prediction_parallel
    warnings.filterwarnings("ignore")
    
    if subj_opt == "ALL":
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        print(subid_list)
        print(len(subid_list))
        
    else: # ("sub-"+sub+"_task-Quantum_cue_eeg-epo.fif")
        subid_list = [subj_opt]
        print(subid_list)
        
    #########################################################################################################
    ##### CROSS TEMPORAL DECODING
    #########################################################################################################
    num_cores = 95
    num_perms = 1
    
    for dkey in ['1HzCopy']: # ,'OrigData']:
        # make output directory if it doesn't already exist
        if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'decoding_all_chans')) ):
            os.mkdir( os.path.join(output_path,'time_freq',dkey,'decoding_all_chans') )

        for sub in subid_list:
            for epoch in ['cue', 'feed']: # ['cue', 'stim', 'feed', 'resp']:
                # vertical line details
                if epoch=='cue':
                    onset_pts = [0, 1.5]
                    offset_pts = [1.0]
                else:
                    onset_pts = [0]
                    offset_pts = [1.25]
                
                # datetime object containing current date and time
                print("starting time: ", datetime.now()) # dd/mm/YY H:M:S
                print("date and time =", datetime.now().strftime("%d/%m/%Y %H:%M:%S"))

                print('-------')
                print((f"running CROSS-TEMPORAL DECODING for subject {sub} and epoch {epoch}"))
                print('-------')
                
                for to_predict in ["state", "task", "color"]: #, "stateD", "state", "task", "color", "entropy", "jointP"]:  # entropy [args.to_predict]
                    print("   running probabalistic decoding with ", to_predict)
                    tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                    times = tfr.times.round(2)
                    
                    # add state derivative and some other stuff in case we want it
                    cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                    sE = np.asarray(cur_df['pSpP_sE'])
                    cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                    cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                    sE_c = sE - 0.5
                    switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                    sE_switch = np.zeros(len(cur_df))
                    sE_switch[switch_indices] = 1
                    cur_df['pSpP_sE_switch'] = sE_switch
                    cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                    cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                    # add uncertainty wieghted task infernece error
                    # err2 = np.where(err==0, -1, err)
                    # taskIe_11 = abs(np.array(tE)-0.5)*err2 # error is -1/0 correct, +1 incorrect
                    err = np.array(cur_df['task_accuracy'])
                    err2 = np.where(err==0, -1, err)
                    cur_df['pSpP_UwE'] = abs(np.array(cur_df['pSpP_tE'])-0.5)*err2 # error is -1/0 correct, +1 incorrect
                    
                    model_est_correct =  cur_df.pSpP_tE.round() == cur_df.task_performed_code
                    # mec_adj = np.asarray(np.where(model_est_correct[:-1]==True,1,0))+np.asarray(np.where(model_est_correct[1:]==True,1,0)) # ==2 means both usable
                    # mec_adj = np.where(mec_adj==2, 1, 0)
                    # cur_df['MEC_adj'] = np.concat([ [np.nan],mec_adj ])
                    cur_df['MEC_adj'] = np.asarray(np.where(model_est_correct==True,1,0))
                    
                    cur_df = cur_df[['subject','block','trial', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next','pSpP_sD_prospective','pSpP_UwE','MEC_adj']]
                    # -- load epoch file
                    tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                    tfr.metadata = tfr_meta
                    
                    if to_predict != "jointP":
                        #### load data and model outputs
                        if to_predict == "state":
                            Y = tfr.metadata.pSpP_sE.values
                        elif to_predict == "task":
                            Y = tfr.metadata.pSpP_tE.values
                        elif to_predict == "color":
                            Y = tfr.metadata.pSpP_cE.values
                        elif to_predict == "entropy":
                            Y = tfr.metadata.pSpP_entropy.values
                        elif to_predict == "stateD":
                            Y = tfr.metadata.pSpP_sD_prospective.values # I want prospective updating so I can see where updating might happen after neg feedback
                        elif to_predict == "stateContrast":
                            Y = tfr.metadata.pSpP_sE.values
                            task_accuracy = tfr.metadata.task_accuracy.values
                            state_switch = tfr.metadata.pSpP_sE_switch.values
                        if to_predict != "entropy":
                            Y = np.where(Y<.05, (Y + ((1/len(Y))/2)), Y) # avoid 0
                            Y = np.where(Y>.95, (Y - ((1/len(Y))/2)), Y) # avoid 1
                    else:
                        # JOINT P 
                        p_s = tfr.metadata.pSpP_sE.values  
                        p_c = tfr.metadata.pSpP_cE.values 
                        jointP = np.stack([(1 - p_s) * (1 - p_c), (1 - p_s) * p_c, p_s * (1 - p_c), p_s * p_c ], axis=1)
                        Y = np.argmax(jointP, axis=1)  #take the max
                        Y = Y.astype(int)
                        
                    if np.any(np.isnan(Y)):
                        print("crashing script bc there are still some nan")
                        "c"+2
                    
                    print(f"\nstart {to_predict} time:-", datetime.now())
                    
                    
                    for mec_subset in [False,True]:
                        #decoding_prediction(tfr, output_path, sub, Y, to_predict, epoch, dkey, num_permutations=num_perms, n_jobs=1) # RUN DECODING
                        # ---- using joblib
                        Y_cond = Y
                        meta_df = tfr.metadata
                        tfr_data = tfr.data 
                        
                        if mec_subset:
                            mec_txt = "_MEC"
                            if to_predict == "jointP":
                                jointP = jointP[meta_df['MEC_adj']==1]
                            tfr_data = tfr_data[meta_df['MEC_adj']==1, :, :, :]
                            Y_cond = Y_cond[meta_df['MEC_adj']==1]
                            meta_df = meta_df[meta_df['MEC_adj']==1]
                        else:
                            mec_txt = ""
                            
                        if to_predict == 'state':
                            # equalize state counts
                            trials_to_keep = []
                            for blk in np.unique(meta_df.block):
                                tmp = np.round(Y_cond[meta_df.block == blk])
                                num_trls = len(Y_cond[meta_df.block == blk])
                                blk_inds = np.ones(len(tmp))
                                # if difference in conditions greater than 2, drop some trials
                                removing_inds = True
                                if (tmp.sum() - (num_trls/2)) > 2: 
                                    # more 1s than 0s
                                    diff_val = int(np.abs( (tmp.sum() - (num_trls/2)) ))
                                    inds = np.where(tmp==1)[0]
                                    inds_to_remove = inds[:diff_val]
                                elif ((num_trls/2) - tmp.sum()) > 2: 
                                    # more 0s than 1s
                                    diff_val = int(np.abs( ((num_trls/2) - tmp.sum()) ))
                                    inds = np.where(tmp==0)[0]
                                    inds_to_remove = inds[:diff_val]
                                else:
                                    removing_inds = False
                                if removing_inds:
                                    blk_inds[inds_to_remove] = 0
                                trials_to_keep.append(blk_inds)
                            subset_keep = np.concat(trials_to_keep)
                            # reduce Y and tfr
                            Y_cond = Y_cond[subset_keep.astype(bool)]
                            meta_df = meta_df[subset_keep.astype(bool)]
                            tfr_data = tfr_data[subset_keep.astype(bool)]
                    
                        if to_predict != "jointP": #                                                               t, tfr_data_full, y, meta_df, num_permutations=1
                            results = Parallel(n_jobs=num_cores, verbose=2)( delayed(crosstemporal_decoding_prediction_parallel)(i, tfr_data, Y_cond, meta_df) for i in range(len(tfr.times)) )
                            # results keys: 't', 'trial_prob', (optional) 'alpha025', alpha05
                            
                            # -- reformat results
                            c_trial_prob = np.zeros((tfr_data.shape[2], len(results), len(results))) # c_trial_prob dims: freq x time(train) x time(test)
                            for t in np.arange(len(results)):
                                c_trial_prob[:,t,:] = results[t]['trial_prob']
                            #np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__cond-'+cond+'-'+subcond+'__'+to_predict+'__r.npy'), c_trial_prob)
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'), c_trial_prob)
                            
                                
                        else:
                            results = Parallel(n_jobs=num_cores, verbose=2)( delayed(crosstemporal_decoding_JPprediction_parallel)(i, tfr_data, Y_cond, meta_df, jointP) for i in range(len(tfr.times)) )
                            # results keys: 't', 'accuracy', 'loss', kl_divergence', (optional) 'alpha025', alpha05
                            # -- reformat results
                            c_accuracy = np.zeros((tfr_data.shape[2], len(results), len(results))) # dims: freq x time
                            c_loss = np.zeros((tfr_data.shape[2], len(results), len(results))) # dims: freq x time
                            c_klDiv = np.zeros((tfr_data.shape[2], len(results), len(results))) # dims: freq x time
                            c_trial_proba = np.zeros((tfr_data.shape[0], len(np.unique(Y_cond)), tfr_data.shape[2], len(results), len(results))) # dims: freq x time
                            c_trial_class = np.zeros((tfr_data.shape[0], tfr_data.shape[2], len(results), len(results))) # dims: freq x time
                            for t in np.arange(len(results)):
                                c_accuracy[:,t,:] = results[t]['accuracy']
                                c_loss[:,t,:] = results[t]['log_loss']
                                c_klDiv[:,t,:] = results[t]['kl_divergence']
                                c_trial_proba[:,:,:,t,:] = results[t]['trial_proba'] # dims will be: [trial, num_classes, freq, train_time, test_time]
                                c_trial_class[:,:,t,:] = results[t]['trial_pred_class'] # dims will be: [trial, num_classes, freq, train_time, test_time]
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'), c_accuracy)
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__loss.npy'), c_loss)
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__kl_divergence.npy'), c_klDiv)
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__trial_pred_proba.npy'), c_trial_proba)
                            np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__trial_pred_class.npy'), c_trial_class)
                        
                        print(f"\nfinish {to_predict} time:-", datetime.now())
                        
                        
                        print('-------')
                        print("loading in full results to generate plots...")
                        print('-------')
                        
                        # #np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__trial_pred_proba.npy'))
                        # # calculate trial to trial changes in dist. using jensen shannon (symmetric KL div.)
                        # jointP_derivative = np.zeros((tfr_data.shape[0],tfr_data.shape[2],tfr_data.shape[3],tfr_data.shape[3])) # trial x freq x train_time x test_time
                        # pp_Nminus1 = np.concat([np.ones((1,c_trial_proba.shape[1],c_trial_proba.shape[2],c_trial_proba.shape[3],c_trial_proba.shape[3]))*0.5, 
                        #                                 c_trial_proba[:-1, :, :, :, :]])
                        # #pp_N = c_trial_proba[1:, :, :, :, :]
                        # for t in np.arange(tfr_data.shape[3]):
                        #     for tt in np.arange(tfr_data.shape[3]):
                        #         for f in np.arange(tfr_data.shape[2]):
                        #             jointP_derivative[:,f,t,tt] = distance.jensenshannon(pp_Nminus1[:,:,f,t,tt], c_trial_proba[:,:,f,t,tt], axis=1) # calculate for each freq and timePt
                        # np.save((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP_derivative.npy'), jointP_derivative) # trial x freq x train_time x test_time
                        
                        
                        if to_predict != "jointP":
                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                            c_vmin = -.25
                            c_vmax = .25
                            c_center = 0
                        else:        
                            #c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+'__accuracy.npy'))
                            c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP_derivative.npy'))
                            c_trial_prob = c_trial_prob.mean(axis=0) # average over trials for now
                            c_vmin = 0.15
                            c_vmax = .35
                            c_center = .25
                        freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                        
                        
                        name_list = ['Delta-1','Delta-2','Delta-3', 'Theta-1','Theta-2', 'Alpha-1','Alpha-2','Alpha-3', 'Beta-1','Beta-2','Beta-3','Beta-4']
                        for idx, freq_r in enumerate([[1,1.5],[1.5,2.5],[2.5,4], [4,6],[6,8], [8,10],[10,12],[12,14], [14,18],[18,22],[22,28],[30,36]]):
                            # -- make a plot of decoding results (y-axis=freq x-axis=time)
                            plot_data = np.squeeze( np.squeeze(np.mean(c_trial_prob[((freqs>=freq_r[0])&(freqs<freq_r[1])), :, :], axis=0)) )
                            plot_df = pd.DataFrame(plot_data, index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, 
                                            cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center)
                            
                            # Downsample the ticks: Keep only every 10th label
                            ticks = ax.get_xticks()
                            labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
                            # Assign original label text to the indices we want to keep
                            for i in range(0, len(ticks), 26):
                                if i < len(ticks):
                                    labels[i] = ax.get_xticklabels()[i].get_text()
                            # Apply the downsampled ticks & labels
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            
                            ticks = ax.get_yticks()
                            labels = ["" for _ in ax.get_yticklabels()] # Start with blank labels
                            # Assign original label text to the indices we want to keep
                            for i in range(0, len(ticks), 26):
                                if i < len(ticks):
                                    labels[i] = ax.get_yticklabels()[i].get_text()
                            # Apply the downsampled ticks & labels
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--')
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--') # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--') # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--')
                            
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)") # formerly freq
                            ax.invert_yaxis()
                            plt.title(f"sub-{sub} {to_predict}")
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__r__plot-128Hz.png'))
                            else:
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__accuracy__plot-128Hz.png'))
                            #plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+name_list[idx]+'__jointP-derivative__accuracy__plot-128Hz.png'))
                            plt.close()
                        
                            
                        
                        
    if args.ttest:
        # ---- generate subject list for group stats
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        color_bar_dict = {'tvalue':{'vmin':-3, 'vmax':3, 'center':0, 'palette':'coolwarm'}, 'pvalue':{'vmin':0, 'vmax':0.1, 'center':0.05, 'palette':'coolwarm_r'}}
        
        # ---- load group files
        for dkey in ['1HzCopy','OrigData']:
            
            for epoch in ['cue', 'feed']: # ['cue', 'stim', 'feed', 'resp']:
                
                # -- quick downsample and calc tfr so that we can save out a downsampled version of results
                epch = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{subid_list[0]}_task-Quantum_{epoch}_eeg-epo.fif"))
                epch.info['bads']=[] # make sure no channels are marked as bad
                epch.drop_bad() # MAYBE DELETE ???
                epch_512div4 = epch.copy().resample(sfreq=64)# downsample!! 512/4 = 128
                freqs_fd = np.logspace(*np.log10([1, 30]), num=30) # made up is fine since it'll be replaced below
                n_cycles = np.logspace(*np.log10([3, 12]), num=30)
                tfr_fd = tfr_morlet(mirror_evoke(epch_512div4), freqs=freqs_fd,  n_cycles=n_cycles, average=False, use_fft=True, return_itc=False, decim=8, n_jobs=12)
                tfr_fd = tfr_fd.crop(tmin = -.75, tmax = 2.75) #trial by chn by freq by time, chop at 1.5s
                tfr_fd = tfr_fd.average()
                times_fd = tfr_fd.times.round(2) #np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-64Hz.npy')) # downsample!! 512/8 = 64
                
                for mec_subset in [False,True]:
                    if mec_subset:
                        mec_txt = "_MEC"
                    else:
                        mec_txt = ""
                        
                
                    # -- load one subj tfr for plots
                    tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[0]}_epoch-{epoch}__tfr.h5"))
                    freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                    #times = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-512Hz.npy'))
                    times = tfr.times.round(2)
                    
                    # vertical line details
                    if epoch=='cue':
                        onset_pts = [0, 1.5]
                        offset_pts = [1.0]
                    else:
                        onset_pts = [0]
                        offset_pts = [1.25]
                    
                    for to_predict in ["state", "task", "color"]: #, "state", "task", "color", "entropy", "jointP"]:  # entropy [args.to_predict]
                    
                        # -- create an array to fill in later    
                        r_maps = np.ones((tfr.shape[2], tfr.shape[3], tfr.shape[3], len(subid_list))) * np.nan # dims: freq x time x time x subject
                        r_maps_clust = np.ones((len(subid_list), tfr.shape[2], tfr.shape[3], tfr.shape[3])) * np.nan # dims: subject x freq x time x time
                        
                        print('-------')
                        print("loading in full results to generate plots...")
                        print('-------')
                        for idx, sub in enumerate(subid_list):
                            # c_trial_prob = [freq, time, permutation_num]
                            if to_predict != "jointP":
                                #c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__cond-'+cond+'__'+to_predict+'__r.npy'))
                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__r.npy'))
                                c_popmean = 0
                                # plotting vars
                                c_vmin = -.25
                                c_vmax = .25
                                c_center = 0
                            else:
                                #c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__cond-'+cond+'__'+to_predict+'__accuracy.npy'))
                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__'+to_predict+mec_txt+'__accuracy.npy'))
                                c_popmean = 0.25 # chance level
                                # plotting vars
                                c_vmin = .15
                                c_vmax = .35
                                c_center = 0.25
                            
                            # c_trial_prob dims: freq x time(train) x time(test)
                            c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                            r_maps[:, :, :, idx] = c_trial_prob # dims:  freq x time x time x subject
                            r_maps_clust[idx, :, :, :] = c_trial_prob # dims:  subject x freq x time x time
                        
                        
                        name_list = ['Delta-1','Delta-2','Delta-3', 'Theta-1','Theta-2', 'Alpha-1','Alpha-2','Alpha-3', 'Beta-1','Beta-2','Beta-3','Beta-4']
                        for idx, freq_r in enumerate([[1,1.5],[1.5,2.5],[2.5,4], [4,6],[6,8], [8,10],[10,12],[12,14], [14,18],[18,22],[22,28],[30,36]]):
                            r_maps_tmp = np.squeeze( np.mean( r_maps[((freqs>=freq_r[0])&(freqs<freq_r[1])), :,:, :], axis=0 ) ) # old dims: freq x time x time x subj
                            r_maps_clust_tmp = np.squeeze( np.mean( r_maps_clust[:, ((freqs>=freq_r[0])&(freqs<freq_r[1])), :,:], axis=1 ) ) - c_popmean # old dims: freq x time x time x subj
                            
                            # ---- loop through each freq and time
                            r_group_stats = np.ones((tfr.shape[3], tfr.shape[3], 2)) * np.nan # dims: time x time x t=0|p=1
                            for t in range(len(times)): # train
                                for tt in range(len(times)): # test
                                    r_group_stats[t,tt,0], r_group_stats[t,tt,1] = stats.ttest_1samp(r_maps_tmp[t,tt,:], popmean=c_popmean, nan_policy='omit')
                            
                            print("saving out group averaged files for ", to_predict," and ", epoch," now")
                            # np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__cond-{cond}__{to_predict}__tvals.npy"), r_group_stats[:,:,0])
                            # np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__cond-{cond}__{to_predict}__pvals.npy"), r_group_stats[:,:,1])
                            if to_predict != "stateContrast":
                                np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__{to_predict}{mec_txt}__tvals.npy"), r_group_stats[:,:,0])
                                np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__{to_predict}{mec_txt}__pvals.npy"), r_group_stats[:,:,1])
                            else:
                                np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__{to_predict}-{sc}__tvals.npy"), r_group_stats[:,:,0])
                                np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__{to_predict}-{sc}__pvals.npy"), r_group_stats[:,:,1])
                            
                            # ---- get cluster mask for XX
                            # M2 = np.ones((len(subid_list), tfr.shape[3], tfr.shape[3])) * c_popmean # set up as all 0 to see if values differ from 0
                            # mask, mat = matrix_permutation(r_maps_clust_tmp, M2, threshold=1.96, p=0.05, ttest=True) # pretty sure mask==1 is sig.
                            n_permutations = 10000 #10000
                            threshold_tfce = dict(start=0, step=0.2)
                            t_tfce, c, p_tfce, _ = permutation_cluster_1samp_test(
                                                                                    r_maps_clust_tmp,
                                                                                    n_jobs=50,
                                                                                    threshold=threshold_tfce,
                                                                                    tail = 1,
                                                                                    adjacency=None,
                                                                                    n_permutations=n_permutations,
                                                                                    out_type="mask",
                                                                                )
                            print("POS min ", p_tfce.min(), " POS max ", p_tfce.max())
                            usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                            c = np.asarray(c)
                            mask1 = c[usable_c,:,:]
                            if p_tfce.min() > 0.05:
                                mask1 = np.zeros((tfr.shape[3], tfr.shape[3]))
                            else:
                                mask1 = np.sum( mask1, axis=0) # True=1, False=0
                                mask1 = np.where(mask1>0, 1, 0)
                            threshold_tfce = dict(start=0, step=-0.2)
                            t_tfce2, c2, p_tfce2, _ = permutation_cluster_1samp_test(
                                                                                    r_maps_clust_tmp,
                                                                                    n_jobs=50,
                                                                                    threshold=threshold_tfce,
                                                                                    tail = -1,
                                                                                    adjacency=None,
                                                                                    n_permutations=n_permutations,
                                                                                    out_type="mask",
                                                                                )
                            print("NEG min ", p_tfce.min(), " NEG max ", p_tfce.max())
                            usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                            c = np.asarray(c)
                            mask2 = c[usable_c,:,:]
                            if p_tfce.min() > 0.05:
                                mask2 = np.zeros((tfr.shape[3], tfr.shape[3]))
                            else:
                                mask2 = np.sum( mask2, axis=0) # True=1, False=0
                                mask2 = np.where(mask2>0, 1, 0)
                                
                            mask = np.where((mask1+mask2)>0, 1, 0)
                            
                            # -- save out mask details real quick for troubleshooting
                            plot_df = pd.DataFrame(mask, index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap="icefire", vmin=c_vmin, vmax=c_vmax, center=c_center) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title("Group Stats - mask")
                            ax.invert_yaxis()
                            # downsample tick labels (should only have to do this once)
                            ticks = ax.get_xticks()
                            labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
                            for i in range(0, len(ticks), 26):
                                if i < len(ticks):
                                    labels[i] = ax.get_xticklabels()[i].get_text()
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            # now show and save
                            plt.show()
                            plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__clustmask__plot.png'))
                            plt.close()
                            
                            mask = 1 - mask
                            
                            for sidx, c_stat in enumerate(['tvalue','pvalue']):
                                # ---- make group stats plots
                                plot_df = pd.DataFrame(r_group_stats[:,:,sidx], index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                                ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap=color_bar_dict[c_stat]['palette'], vmin=color_bar_dict[c_stat]['vmin'], vmax=color_bar_dict[c_stat]['vmax'], center=color_bar_dict[c_stat]['center']) 
                                ax.invert_yaxis()
                                plt.xlabel("time point (test)")
                                plt.ylabel("time point (train)")
                                plt.title(f"Group Stats - {c_stat}")
                                ax.set_xticks(ticks[::26])
                                ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                                ax.set_yticks(ticks[::26])
                                ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                                # add lines representing onsets and offsets
                                plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                for on in onset_pts:
                                    ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                    ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                for off in offset_pts:
                                    ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                    ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                plt.show()
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__'+c_stat+'__plot.png'))
                                plt.close()
                                
                                # -- do version with masked data to show only sig cluster
                                ax = sns.heatmap(plot_df, mask=mask, xticklabels=times, yticklabels=times, cmap="icefire", vmin=color_bar_dict[c_stat]['vmin'], vmax=color_bar_dict[c_stat]['vmax'], center=color_bar_dict[c_stat]['center']) 
                                ax.invert_yaxis()
                                plt.xlabel("time point (test)")
                                plt.ylabel("time point (train)")
                                plt.title(f"Group Stats - {c_stat} masked ")
                                ax.set_xticks(ticks[::26])
                                ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                                ax.set_yticks(ticks[::26])
                                ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                                # add lines representing onsets and offsets
                                plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                for on in onset_pts:
                                    ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                    ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                for off in offset_pts:
                                    ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                    ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                plt.show()
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__'+c_stat+'-masked__plot.png'))
                                plt.close()
                            
                            
                            # ---- make group stats plots
                            plot_df = pd.DataFrame(np.mean(r_maps_tmp,axis=2), index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center) 
                            ax.invert_yaxis()
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title(f"Group Stats - correlation (r) values")
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__r__plot.png'))
                            else:
                                #plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy__plot.png'))
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__accuracy__plot.png'))
                            plt.close()
                            
                            # -- do version with masked data to show only sig cluster
                            ax = sns.heatmap(plot_df, mask=mask, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center) 
                            ax.invert_yaxis()
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title(f"Group Stats - correlation (r) values masked ")
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__r-masked__plot.png'))
                            else:
                                #plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy-masked__plot.png'))
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__accuracy-masked__plot.png'))
                            plt.close()
                            
                            
                            # subect level plots all in one figure for quick glean of results
                            num_rows = 8
                            num_cols = 5
                            fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, sharex=True, sharey=True, figsize=(10*num_rows, 10*num_cols))
                            s_count = 0
                            for rr in range(num_rows):
                                for cc in range(num_cols):
                                    if s_count < len(subid_list):
                                        tmp_df = pd.DataFrame(r_maps_tmp[:,:,s_count], index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                                        sns.heatmap(tmp_df, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center, ax=ax[rr][cc]) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                        ax[rr][cc].set_title(subid_list[s_count])
                                        ax[rr][cc].invert_yaxis()
                                        ax[rr][cc].set_xticks(ticks[::26])
                                        ax[rr][cc].set_xticklabels(labels[::26], rotation=45, ha='right')
                                        ax[rr][cc].set_yticks(ticks[::26])
                                        ax[rr][cc].set_yticklabels(labels[::26], rotation=45, ha='right')
                                        # add lines representing onsets and offsets
                                        ax[rr][cc].axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                        for on in onset_pts:
                                            ax[rr][cc].axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                            ax[rr][cc].axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                        for off in offset_pts:
                                            ax[rr][cc].axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                            ax[rr][cc].axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                        s_count += 1
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title("Group Stats - correlation (r) values")
                            plt.tight_layout()
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats-'+str(len(subid_list))+'subjs__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__r__plot.png'))
                            else:
                                #plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy__plot.png'))
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__'+to_predict+mec_txt+'__accuracy__plot.png'))
                            plt.close()
                                











if args.run_rsa:
    from scipy.stats.mstats import winsorize
    import statsmodels.formula.api as smf
    warnings.filterwarnings("ignore")
    
    if subj_opt == "ALL":
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        print(subid_list)
        print(len(subid_list))
        
    else: # ("sub-"+sub+"_task-Quantum_cue_eeg-epo.fif")
        subid_list = [subj_opt]
        print(subid_list)
    
    def calc_JSD(p_mat, break_pts, pair_type='full'):
        """
        inputs:
            p_mat: probability matrix where rows=trials and cols=conds(must be at least len 2)
            pair_type: adj | full ... adj only returns dist between ADJACENT trials ... full returns dist between ALL trials
        output:
            dist_arr: dimensions depend on pair_type, distances between p_mat trials
        """
        # set up previous for comparison
        pp_Nminus1 = np.concat([ np.ones((1,p_mat.shape[1]))*0.5,  p_mat[:-1, :] ])
        pp_Nminus1[break_pts, :] = 0.5
        
        if pair_type=='full':
            dist_ests = np.ones( (p_mat.shape[0], p_mat.shape[0]) ) * np.nan
            for rr in range(p_mat.shape[0]):
                dist_ests[rr,:] = distance.jensenshannon(np.stack( (pp_Nminus1[rr,:],) * p_mat.shape[0] ), p_mat, axis=1)
            # for rr in range(p_mat.shape[0]):
            #     for cc in range(p_mat.shape[0]):
            #         dist_ests[rr,cc] = distance.jensenshannon(pp_Nminus1[rr,:], p_mat[cc,:])
        else:
            dist_ests = np.ones( p_mat.shape[0] ) * np.nan
            dist_ests = distance.jensenshannon(pp_Nminus1, p_mat, axis=1) # calculate dist btw adj trials only
        
        return dist_ests
    
    def norm_epochs_parallel(ii, tfr_data):
        """
        inputs:
            tfr_data: time-frequency data ... dims either [trials x freqs x times] or [trials x chans x times]
            ii: current channel or frequency (only two dims we can run in parallel)
        output:
            dict: normalized epoch vector & usable eeg trials vector
        """
        eeg_blocks = list(tfr.metadata.block)
        eeg_trials = list(tfr.metadata.trial)
        usable_eeg_trls = np.zeros(len(cur_df))
        indices = np.arange(tfr_data.shape[0])
        epo_norm_vec = np.ones( (len(cur_df), tfr_data.shape[1], tfr_data.shape[2]) ) * np.nan # e.g., [trials x freqs x times]
        for f in range(tfr_data.shape[1]):
            for trl in range(tfr_data.shape[0]):
                c_mean = np.nanmean( tfr_data[(indices!=trl), f, :] )
                # put in proper location based on full trial structure
                trl_mod = int(eeg_trials[trl] + ((1-eeg_blocks[trl])*65)) # had to hard code max trial as 65
                usable_eeg_trls[trl_mod] = 1 # save out vec of what trials were usable
                epo_norm_vec[trl, f, :] = tfr_data[trl, f, :] - c_mean
                
        return {'norm_vec':epo_norm_vec, 'usable_eeg_trials':usable_eeg_trls}
    
    def neural_dist(ff, tfr_data_norm, times, pair_type='full'):
        """
        inputs:
            tfr_data_norm: time-frequency data ... dims [trials x chans x times]
            ff: current frequency (above variable should be reduced when input to this function)
            times: associated epoch times
            pair_type: adj | full ... adj only returns dist between ADJACENT trials ... full returns dist between ALL trials 
        output:
            dict: xxx
        """
        all_trls = np.arange(tfr_data_norm.shape[0])
        
        # window periods ... [-500 0] ... [0 500] ... [500 1000] ... [1000 1500] ... [1500 2000] ... [2000 2500]
        #                    baseline    cue early     cue late         delay        probe early     probe late
        time_pts_1 = ( (times >= -.500) & (times <= 0) )
        time_pts_2 = ( (times >= 0) & (times <= .500) )
        time_pts_3 = ( (times >= .500) & (times <= 1.000) )
        time_pts_4 = ( (times >= 1.000) & (times <= 1.500) )
        time_pts_5 = ( (times >= 1.500) & (times <= 2.000) )
        time_pts_6 = ( (times >= 2.000) & (times <= 2.500) )

        if pair_type=='full':
            upper_tri_inds = np.triu_indices(tfr_data_norm.shape[0], k=1)
            
            RDM_aT_1 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            RDM_aT_2 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            RDM_aT_3 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            RDM_aT_4 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            RDM_aT_5 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            RDM_aT_6 = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
            for t_p in range(tfr_data_norm.shape[0]):
                for t_c in range(tfr_data_norm.shape[0]):
                    RDM_aT_1[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_1].flatten(), tfr_data_norm[t_c,:, time_pts_1].flatten() )[0,1] # vec of chans x time
                    RDM_aT_2[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_2].flatten(), tfr_data_norm[t_c,:, time_pts_2].flatten() )[0,1] # vec of chans x time
                    RDM_aT_3[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_3].flatten(), tfr_data_norm[t_c,:, time_pts_3].flatten() )[0,1] # vec of chans x time
                    RDM_aT_4[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_4].flatten(), tfr_data_norm[t_c,:, time_pts_4].flatten() )[0,1] # vec of chans x time
                    RDM_aT_5[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_5].flatten(), tfr_data_norm[t_c,:, time_pts_5].flatten() )[0,1] # vec of chans x time
                    RDM_aT_6[t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[t_p,:, time_pts_6].flatten(), tfr_data_norm[t_c,:, time_pts_6].flatten() )[0,1] # vec of chans x time

            return {'rdm1':RDM_aT_1[upper_tri_inds], 'rdm2':RDM_aT_2[upper_tri_inds], 'rdm1':RDM_aT_3[upper_tri_inds], 'rdm2':RDM_aT_4[upper_tri_inds], 'rdm1':RDM_aT_5[upper_tri_inds], 'rdm2':RDM_aT_6[upper_tri_inds], 'freq':ff}
        
        elif pair_type=='adj':
            RDM_aT_1 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            RDM_aT_2 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            RDM_aT_3 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            RDM_aT_4 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            RDM_aT_5 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            RDM_aT_6 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials] .. 1st trial will be NaN (no meaningfull comparison)
            for trl in range(tfr_data_norm.shape[0]-1):
                RDM_aT_1[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[(trl+1),:, time_pts_1].flatten() )[0,1] 
                RDM_aT_2[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_2].flatten(), tfr_data_norm[(trl+1),:, time_pts_2].flatten() )[0,1]
                RDM_aT_3[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_3].flatten(), tfr_data_norm[(trl+1),:, time_pts_3].flatten() )[0,1] 
                RDM_aT_4[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_4].flatten(), tfr_data_norm[(trl+1),:, time_pts_4].flatten() )[0,1]
                RDM_aT_5[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_5].flatten(), tfr_data_norm[(trl+1),:, time_pts_5].flatten() )[0,1] 
                RDM_aT_6[(trl+1)] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_6].flatten(), tfr_data_norm[(trl+1),:, time_pts_6].flatten() )[0,1]

            return {'rdm1':RDM_aT_1, 'rdm2':RDM_aT_2, 'rdm1':RDM_aT_3, 'rdm2':RDM_aT_4, 'rdm1':RDM_aT_5, 'rdm2':RDM_aT_6, 'freq':ff}
        
    def neural_dist_withinTrial(ff, tfr_data_norm, times):
        """
        inputs:
            tfr_data_norm: time-frequency data ... dims [trials x chans x times]
            ff: current frequency (above variable should be reduced when input to this function)
            times: associated epoch times
            
        output:
            dict: xxx
        """
        all_trls = np.arange(tfr_data_norm.shape[0])
        
        # window periods ... [-500 0] ... [0 500] ... [500 1000] ... [1000 1500] ... [1500 2000] ... [2000 2500]
        #                    baseline    cue early     cue late         delay        probe early     probe late
        time_pts_1 = ( (times >= -.500) & (times <= 0) )
        time_pts_2 = ( (times >= 0) & (times <= .500) )
        time_pts_3 = ( (times >= .500) & (times <= 1.000) )
        time_pts_4 = ( (times >= 1.000) & (times <= 1.500) )
        time_pts_5 = ( (times >= 1.500) & (times < 2.000) )
        time_pts_6 = ( (times >= 2.000) & (times <= 2.500) )
        #print(time_pts_1.sum(), time_pts_2.sum(), time_pts_3.sum(), time_pts_4.sum(), time_pts_5.sum(), time_pts_6.sum())
        
        RDM_aT_12 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_13 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_14 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_15 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_16 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_23 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_24 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_25 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_26 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_34 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_35 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_36 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_45 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_46 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        RDM_aT_56 = np.ones( (tfr_data_norm.shape[0]) ) * np.nan # dims [trials x trials]
        
        for trl in range(tfr_data_norm.shape[0]):
            RDM_aT_12[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[trl,:, time_pts_2].flatten() )[0,1]
            RDM_aT_13[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[trl,:, time_pts_3].flatten() )[0,1] 
            RDM_aT_14[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[trl,:, time_pts_4].flatten() )[0,1]
            RDM_aT_15[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[trl,:, time_pts_5].flatten() )[0,1] 
            RDM_aT_16[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_1].flatten(), tfr_data_norm[trl,:, time_pts_6].flatten() )[0,1]
            RDM_aT_23[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_2].flatten(), tfr_data_norm[trl,:, time_pts_3].flatten() )[0,1] 
            RDM_aT_24[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_2].flatten(), tfr_data_norm[trl,:, time_pts_4].flatten() )[0,1]
            RDM_aT_25[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_2].flatten(), tfr_data_norm[trl,:, time_pts_5].flatten() )[0,1] 
            RDM_aT_26[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_2].flatten(), tfr_data_norm[trl,:, time_pts_6].flatten() )[0,1]
            RDM_aT_34[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_3].flatten(), tfr_data_norm[trl,:, time_pts_4].flatten() )[0,1]
            RDM_aT_35[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_3].flatten(), tfr_data_norm[trl,:, time_pts_5].flatten() )[0,1] 
            RDM_aT_36[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_3].flatten(), tfr_data_norm[trl,:, time_pts_6].flatten() )[0,1]
            RDM_aT_45[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_4].flatten(), tfr_data_norm[trl,:, time_pts_5].flatten() )[0,1] 
            RDM_aT_46[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_4].flatten(), tfr_data_norm[trl,:, time_pts_6].flatten() )[0,1]
            RDM_aT_56[trl] = 1 - np.corrcoef( tfr_data_norm[trl,:, time_pts_5].flatten(), tfr_data_norm[trl,:, time_pts_6].flatten() )[0,1]

        return {'rdm12':RDM_aT_12, 'rdm13':RDM_aT_13, 'rdm14':RDM_aT_14, 'rdm15':RDM_aT_15, 'rdm16':RDM_aT_16, 
                'rdm23':RDM_aT_23, 'rdm24':RDM_aT_24, 'rdm25':RDM_aT_25, 'rdm26':RDM_aT_26, 
                'rdm34':RDM_aT_34, 'rdm35':RDM_aT_35, 'rdm36':RDM_aT_36, 
                'rdm45':RDM_aT_45, 'rdm46':RDM_aT_46, 
                'rdm56':RDM_aT_56, 'freq':ff}
    
    
    
    def neural_dist_acrossTrial_ctd(ff, tfr_data_norm, times):
        """
        cross-temporal decoding style (split into chunks)
        inputs:
            tfr_data_norm: time-frequency data ... dims [trials x chans x times]
            ff: current frequency (above variable should be reduced when input to this function)
            times: associated epoch times
            
        output:
            dict: xxx
        """
        # get shape of full time period we will consider ... [-500 2500]
        time_dim = int( np.sum( ( (times >= -.500) & (times < 2.500) ) ) ) # 384 time points
        # split to 64 time points in "6 sections" with "4 subsections" ... 384 / 6 / 4 = 16 ... dimes: N x 24 x 16
        input_data_3d = tfr_data_norm[:,:,((times >= -.500)&(times < 2.500))].reshape(tfr_data_norm.shape[0], tfr_data_norm.shape[1], 6*4, int(time_dim/6/4)) # 4d matrix: trials x chan x section x time_pts 
        ctmatrix = (np.ones((input_data_3d.shape[0], int(6*4), int(6*4)))*np.nan) # 3d matrix: trial x time_section x time_section ... [N x 24 x 24]
        
        for trl in range(input_data_3d.shape[0]):
            if trl==0:
                continue # skip first trial since comparing across trials
            # 1 - np.corrcoef( S1 , S2 ) # S1-S24, want all combinations
            for ss_prev in range(input_data_3d.shape[-1]):
                for ss_curr in range(input_data_3d.shape[-1]):
                    ctmatrix[ trl, ss_prev, ss_curr ] = 1 - np.corrcoef( input_data_3d[int(trl-1), :, ss_prev, :].flatten(), input_data_3d[trl, :, ss_curr, :].flatten() )[0,1]

        return {'rdm':ctmatrix, 'freq':ff}
    
    def neural_dist_withinTrial_ctd(ff, tfr_data_norm, times):
        """
        cross-temporal decoding style (split into chunks)
        inputs:
            tfr_data_norm: time-frequency data ... dims [trials x chans x times]
            ff: current frequency (above variable should be reduced when input to this function)
            times: associated epoch times
            
        output:
            dict: xxx
        """
        # get shape of full time period we will consider ... [-500 2500]
        time_dim = int( np.sum( ( (times >= -.500) & (times < 2.500) ) ) ) # 384 time points
        # split to 64 time points in "6 sections" with "4 subsections" ... 384 / 6 / 4 = 16 ... dimes: N x 24 x 16
        input_data_3d = tfr_data_norm[:,:,((times >= -.500)&(times < 2.500))].reshape(tfr_data_norm.shape[0], tfr_data_norm.shape[1], 6*4, int(time_dim/6/4)) # 4d matrix: trials x chan x section x time_pts 
        ctmatrix = (np.ones((input_data_3d.shape[0], int(6*4), int(6*4)))*np.nan) # 3d matrix: trial x time_section x time_section ... [N x 24 x 24]
        # window periods ... [-500 0] ... [0 500] ... [500 1000] ... [1000 1500] ... [1500 2000] ... [2000 2500]
        #                    baseline    cue early     cue late         delay        probe early     probe late
        #                pre-response    feed early   feed middle     feed late       ITI early       ITI late
        # time_pts_1 = ( (times >= -.500) & (times < 0) ) # 64 sample points (500ms)
        # time_pts_2 = ( (times > 0) & (times <= .500) )
        # time_pts_3 = ( (times > .500) & (times <= 1.000) )
        # time_pts_4 = ( (times > 1.000) & (times <= 1.500) )
        # time_pts_5 = ( (times > 1.500) & (times <= 2.000) )
        # time_pts_6 = ( (times > 2.000) & (times <= 2.500) )
        #print(time_pts_1.sum(), time_pts_2.sum(), time_pts_3.sum(), time_pts_4.sum(), time_pts_5.sum(), time_pts_6.sum())
        
        for trl in range(input_data_3d.shape[0]):
            # 1 - np.corrcoef( S1 , S2 ) # S1-S24, want all combinations
            for ss_prev in range(input_data_3d.shape[-1]):
                for ss_curr in range(input_data_3d.shape[-1]):
                    ctmatrix[ trl, ss_prev, ss_curr ] = 1 - np.corrcoef( input_data_3d[trl, :, ss_prev, :].flatten(), input_data_3d[trl, :, ss_curr, :].flatten() )[0,1]

        return {'rdm':ctmatrix, 'freq':ff}
    
    
    def make_stats_dict(freq, model, iv_list=['intercept','sM','cM','tM','eM','GroupVar']):
        return pd.DataFrame({
                                'freq_bin': freq,
                                'IV': iv_list,
                                'coef': np.round(model.params, 4),
                                'std_err': np.round(model.bse, 4),
                                'z_value': np.round(model.params / model.bse, 4),  # compute z-values
                                'p_value': np.round(model.pvalues, 4)
                            })
        

    #########################################################################################################
    ##### RSA
    #########################################################################################################
    num_cores = 105
    num_perms = 1
    
    for dkey in ['1HzCopy']: # ,'OrigData']:
        # make output directory if it doesn't already exist
        if not( os.path.exists(os.path.join(output_path,'time_freq',dkey,'decoding_all_chans')) ):
            os.mkdir( os.path.join(output_path,'time_freq',dkey,'decoding_all_chans') )

        for epoch in ['cue']:  # , 'feed'

            jP = []
            sM = []
            cM = []
            tM = []
            eM = []
            zD = []
            ss = []
            mec = []
            
            tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-10083_epoch-{epoch}__tfr.h5"))
            rdm5d = np.ones( (len(subid_list), tfr.data.shape[0], tfr.data.shape[2], 24, 24) ) * np.nan # subj x trial x freq x section x section
            
            rdm = {} # {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}

            rdmC = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdmP = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            
            rdm12 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm13 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm14 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm15 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm16 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm23 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm24 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm25 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm26 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm34 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm35 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm36 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm45 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm46 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            rdm56 = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[], 8:[], 9:[], 10:[], 11:[], 12:[], 13:[], 14:[], 15:[], 16:[], 17:[], 18:[], 19:[], 20:[], 21:[], 22:[], 23:[], 24:[], 25:[], 26:[], 27:[], 28:[], 29:[]}
            
            for sidx, sub in enumerate(subid_list):
                # vertical line details
                if epoch=='cue':
                    onset_pts = [0, 1.5]
                    offset_pts = [1.0]
                else:
                    onset_pts = [0]
                    offset_pts = [1.25]
                
                # datetime object containing current date and time
                print("starting time: ", datetime.now()) # dd/mm/YY H:M:S
                print("date and time =", datetime.now().strftime("%d/%m/%Y %H:%M:%S"))

                print('-------')
                print((f"running RSA for subject {sub} and epoch {epoch}"))
                print('-------')
                
                # -- load TFR data
                tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{sub}_epoch-{epoch}__tfr.h5"))
                times = tfr.times.round(2)
                freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick

                # add state derivative and some other stuff in case we want it
                cur_df = pd.read_csv(os.path.join(model_dir, 'sub-'+sub+'_dataframe_model-pSpP.csv'))
                sE = np.asarray(cur_df['pSpP_sE'])
                cur_df['pSpP_sD'] = np.abs( sE - np.concatenate([np.asarray([0.5]), sE[:-1]]) ) # since we don't care direction
                cur_df['pSpP_sD_prospective'] = np.abs( sE - np.concatenate([sE[1:], np.asarray([0])]) )
                sE_c = sE - 0.5
                switch_indices = np.where( ((sE_c[:-1] >= 0) & (sE_c[1:] < 0) | (sE_c[:-1] < 0) & (sE_c[1:] >= 0)) )[0]
                sE_switch = np.zeros(len(cur_df))
                sE_switch[switch_indices] = 1
                cur_df['pSpP_sE_switch'] = sE_switch
                cur_df['pSpP_sE_switch_prev'] = np.concatenate([np.asarray([0]), sE_switch[:-1]])
                cur_df['pSpP_sE_switch_next'] = np.concatenate([sE_switch[1:], np.asarray([0])])
                # adding Joint P
                p_s = cur_df.pSpP_sE.values  
                p_c = cur_df.pSpP_cE.values 
                jointP = np.stack([(1 - p_s) * (1 - p_c), (1 - p_s) * p_c, p_s * (1 - p_c), p_s * p_c ], axis=1)
                stateM = np.stack([(1 - p_s) * (1 - p_c) + (1 - p_s) * p_c, 
                                    p_s * (1 - p_c) + p_s * p_c ], axis=1)
                colorM = np.stack([(1 - p_s) * (1 - p_c) + p_s * (1 - p_c), 
                                    (1 - p_s) * p_c + p_s * p_c ], axis=1)
                taskM = np.stack([(1 - p_s) * (1 - p_c) + p_s * p_c, 
                                    (1 - p_s) * p_c + p_s * (1 - p_c) ], axis=1)
                Y = np.argmax(jointP, axis=1)  #take the max
                Y = Y.astype(int)
                cur_df['JP_winning_cell'] = Y
                blk_breaks = np.where(cur_df['trial']==1, 1, 0) # 1=block start, 0=within block
                cur_df['jointP_derivative'] = calc_JSD(jointP, blk_breaks, pair_type='adj')
                cur_df['stateM_derivative'] = calc_JSD(stateM, blk_breaks, pair_type='adj')
                cur_df['colorM_derivative'] = calc_JSD(colorM, blk_breaks, pair_type='adj')
                cur_df['taskM_derivative'] = calc_JSD(taskM, blk_breaks, pair_type='adj')
                zRTdiff = np.concat([ [np.nan], np.asarray(cur_df['zscored_RT'][1:]) - np.asarray(cur_df['zscored_RT'][:-1]) ])
                zRTdiff[blk_breaks] = np.nan
                cur_df['zscored_RT_diff'] = zRTdiff
                
                corr_matrix = cur_df[['jointP_derivative','stateM_derivative','colorM_derivative','taskM_derivative','zscored_RT_diff']].corr()
                print(corr_matrix)

                cur_df = cur_df[['subject','block','trial', 'pSpP_tE', 'pSpP_entropy', 'pSpP_sD', 'pSpP_sE_switch', 'pSpP_sE_switch_prev', 'pSpP_sE_switch_next','pSpP_sD_prospective',
                                    'JP_winning_cell','jointP_derivative','stateM_derivative','colorM_derivative','taskM_derivative','zscored_RT','response_time','zscored_RT_diff','task_performed_code']] # re-do tE since I accidentally flipped face and scene when originally generating
                # -- combine full df with metadata (subset) in TFR object
                original_metadata = tfr.metadata
                original_metadata.drop(columns=['pSpP_tE']) # remove original since I accidentally saved p(scene_task) instead of p(face_task)
                tfr_meta = pd.merge(tfr.metadata, cur_df, on=['subject','block','trial'], how='left')
                tfr.metadata = tfr_meta # will restrict to only trials with usable epochs
                
                # # JOINT P - ALL trials [N x N]
                # jointP_mat = calc_JSD(jointP, blk_breaks, pair_type='full')
                # stateM_mat = calc_JSD(stateM, blk_breaks, pair_type='full')
                # colorM_mat = calc_JSD(colorM, blk_breaks, pair_type='full')
                # taskM_mat = calc_JSD(taskM, blk_breaks, pair_type='full')

                # trial-to-trial changes in zRT
                # cur_df['zscored_RT_w'] = winsorize(cur_df['zscored_RT'], limits=[0.05, 0.05])
                # zRT_mat = np.ones( (len(cur_df), len(cur_df)) ) * np.nan
                # for rr in range(len(cur_df)):
                #     for cc in range(len(cur_df)):
                #         zRT_mat[rr,cc] = cur_df['zscored_RT_w'][cc] - cur_df['zscored_RT_w'][rr] # row=prev, col=current
                cur_df['zscored_RT_w'] = winsorize(cur_df['zscored_RT'], limits=[0.05, 0.05])
                zRTdiff = np.concat([ [np.nan], np.asarray(cur_df['zscored_RT_w'][1:]) - np.asarray(cur_df['zscored_RT_w'][:-1]) ])
                cur_df['zscored_RT_diff'] = zRTdiff
                
                # add entropy to control for uncertainty effects on data
                # entropy_mat = np.ones( (len(cur_df), len(cur_df)) ) * np.nan
                # for rr in range(len(cur_df)):
                #     entropy_mat[rr,:] = cur_df['pSpP_entropy'] - np.stack( (cur_df['pSpP_entropy'][rr],) * len(cur_df) )
                cur_df['pSpP_entropy_w'] = winsorize(cur_df['pSpP_entropy'], limits=[0.00, 0.05])
                eM_derivative = np.concat([ [np.nan], np.asarray(cur_df['pSpP_entropy_w'][1:]) - np.asarray(cur_df['pSpP_entropy_w'][:-1]) ])
                cur_df['entropyM_derivative'] = eM_derivative
                
                # mask of trial-to-trial where model estimated task performed was correct (no reason to use trials where model was wrong since JP shoudl also be wrong)
                model_est_correct =  cur_df.pSpP_tE.round() == cur_df.task_performed_code
                real_response = np.where(cur_df['response_time'] < 0, 0, 1)
                model_est_correct = np.where(model_est_correct==real_response, 1, 0)
                # MEC_mask = np.ones( (len(cur_df), len(cur_df)) ) * np.nan
                # for rr in range(len(cur_df)):
                #     MEC_mask[rr,:] = np.stack( (model_est_correct[rr],) * len(cur_df) ) == model_est_correct # 1=keep, 0=toss
                # adj version
                mec_adj = np.asarray(np.where(model_est_correct[:-1]==True,1,0))+np.asarray(np.where(model_est_correct[1:]==True,1,0)) # ==2 means both usable
                mec_adj = np.where(mec_adj==2, 1, 0)
                
                #lower_tri_inds = np.tril_indices(len(cur_df), k=-1)
                upper_tri_inds = np.triu_indices(len(cur_df), k=1)
                
                # add lower triangle to list
                # jP.append( jointP_mat[upper_tri_inds] )
                # sM.append( stateM_mat[upper_tri_inds] )
                # cM.append( colorM_mat[upper_tri_inds] )
                # tM.append( taskM_mat[upper_tri_inds] )
                # eM.append( entropyM_mat[upper_tri_inds] )
                # zD.append( zRT_mat[upper_tri_inds] )
                # mec.append( MEC_mask[upper_tri_inds] )
                # ss.append( np.repeat( [int(sub)], (len(cur_df)**2 - len(cur_df))/2 ) )
                jP.append( cur_df['jointP_derivative'][1:] ) # jointP_mat[upper_tri_inds] )
                sM.append( cur_df['stateM_derivative'][1:] ) # stateM_mat[upper_tri_inds] )
                cM.append( cur_df['colorM_derivative'][1:] ) # colorM_mat[upper_tri_inds] )
                tM.append( cur_df['taskM_derivative'][1:] ) # taskM_mat[upper_tri_inds] )
                eM.append( cur_df['entropyM_derivative'][1:] ) # entropyM_mat[upper_tri_inds] )
                zD.append( cur_df['zscored_RT_diff'][1:] ) #zRT_mat[upper_tri_inds] )
                mec.append( mec_adj ) # MEC_mask[upper_tri_inds] )
                ss.append( cur_df['subject'][1:] ) # np.repeat( [int(sub)], (len(cur_df)**2 - len(cur_df))/2 ) )

                # -------- EEG DATA MANIPULATIONS --------- #

                # -- normalize epochs
                print("# - - - - - - - normalizing epochs - - - - - - - #")
                tfr_data = tfr.data # trials x chans x freqs x time
                tfr_data_norm = np.ones( (len(cur_df), tfr_data.shape[1], tfr_data.shape[2],  tfr_data.shape[3]) ) * np.nan
                norm_results = Parallel(n_jobs=16, verbose=2)( delayed(norm_epochs_parallel)(ii, tfr_data[:,ii,:,:]) for ii in range(tfr_data.shape[1]) )
                #norm_results = Parallel(n_jobs=tfr_data.shape[1], verbose=2)( delayed(norm_epochs_parallel)(ii, tfr_data[:,ii,:,:]) for ii in range(tfr_data.shape[1]) )
                # results keys: 'norm_vec', 'usable_eeg_trials'
                for c in range(tfr_data.shape[1]):
                    tfr_data_norm[:,c,:,:] = norm_results[c]['norm_vec']
                usable_eeg_trls = norm_results[c]['usable_eeg_trials']

                # print("# - - - - - - - calculating neural RDMs - - - - - - - #")
                # rsa_results = Parallel(n_jobs=tfr_data_norm.shape[2], verbose=2)( delayed(neural_dist)(ff, tfr_data_norm[:,:,ff,:], times, pair_type='adj') for ff in range(tfr_data_norm.shape[2]) )
                # # results keys: 'rdmC', 'rdmP', 'ff'    neural_dist(ff, tfr_data_norm, times, pair_type='full', win1=[0.0, 1.0], win2=[1.5, 2.5])
                # for f in range(tfr_data.shape[2]):
                #     rdmC[f].append( rsa_results[f]['rdmC'][1:] )
                #     rdmP[f].append( rsa_results[f]['rdmP'][1:] )
                
                # print("# - - - - - - - calculating neural RDMs for within trial time periods - - - - - - - #")
                # rsa_results = Parallel(n_jobs=tfr_data_norm.shape[2], verbose=2)( delayed(neural_dist_withinTrial)(ff, tfr_data_norm[:,:,ff,:], times) for ff in range(tfr_data_norm.shape[2]) )
                # # results keys: 'rdmC', 'rdmP', 'ff'    neural_dist(ff, tfr_data_norm, times, pair_type='full', win1=[0.0, 1.0], win2=[1.5, 2.5])
                # for f in range(tfr_data.shape[2]):
                #     rdm12[f].append( rsa_results[f]['rdm12'][1:] )
                #     rdm13[f].append( rsa_results[f]['rdm13'][1:] )
                #     rdm14[f].append( rsa_results[f]['rdm14'][1:] )
                #     rdm15[f].append( rsa_results[f]['rdm15'][1:] )
                #     rdm16[f].append( rsa_results[f]['rdm16'][1:] )
                #     rdm23[f].append( rsa_results[f]['rdm23'][1:] )
                #     rdm24[f].append( rsa_results[f]['rdm24'][1:] )
                #     rdm25[f].append( rsa_results[f]['rdm25'][1:] )
                #     rdm26[f].append( rsa_results[f]['rdm26'][1:] )
                #     rdm34[f].append( rsa_results[f]['rdm34'][1:] )
                #     rdm35[f].append( rsa_results[f]['rdm35'][1:] )
                #     rdm36[f].append( rsa_results[f]['rdm36'][1:] )
                #     rdm45[f].append( rsa_results[f]['rdm45'][1:] )
                #     rdm46[f].append( rsa_results[f]['rdm46'][1:] )
                #     rdm56[f].append( rsa_results[f]['rdm56'][1:] )
                
                print("# - - - - - - - calculating neural RDMs for ACROSS trial time periods - - - - - - - #")
                if os.path.exists( os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_across_trial_RDM.npy") ):
                    full_RDM = np.load(os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_across_trial_RDM.npy"))
                else:
                    rsa_results = Parallel(n_jobs=10, verbose=2)( delayed(neural_dist_acrossTrial_ctd)(ff, np.squeeze(tfr_data_norm[:,:,ff,:]), times) for ff in range(tfr_data_norm.shape[2]) )
                    #rsa_results = Parallel(n_jobs=tfr_data_norm.shape[2], verbose=2)( delayed(neural_dist_acrossTrial_ctd)(ff, np.squeeze(tfr_data_norm[:,:,ff,:]), times) for ff in range(tfr_data_norm.shape[2]) )
                    # results keys: 'rdm', 'ff'  
                    full_RDM = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[2], rsa_results[0]['rdm'].shape[-1], rsa_results[0]['rdm'].shape[-1] ) ) * np.nan # [trials x freq x section x section]
                    for f in range(tfr_data.shape[2]):
                        full_RDM[:,f,:,:] = rsa_results[f]['rdm']
                    np.save(os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_across_trial_RDM.npy"), full_RDM)
                #rdm_all_subjs.append(full_RDM)
                #rdm5d[sidx, :,:,:,:] = full_RDM
                
                # rdm[f].append(full_RDM) # add rdm to current subejct list
                # -- running stats for each cell in the 24x24 time_section matrix, trials as observations
                upper_sect_inds = np.triu_indices( full_RDM.shape[-1], k=1 ) # upper triangle for 24 x 24 RDM
                for f in range(tfr_data.shape[2]):
                    if sidx==0:
                        rdm[f] = {}
                    prev_inds = np.arange(full_RDM.shape[-1] -1) # s-s: 1-2, 2-3, ..., 23-24 (length = 23)
                    curr_inds = np.arange(full_RDM.shape[-1] -1)+1 # s-s: 1-2, 2-3, ..., 23-24 (length = 23)   
                    for cc in range(int(len(prev_inds))):
                        if sidx==0:
                            rdm[f][cc] = [np.squeeze(full_RDM[1:, f, prev_inds[cc], curr_inds[cc]]).flatten()] # all trials for current cell comparison
                        else:
                            rdm[f][cc].append(np.squeeze(full_RDM[1:, f, prev_inds[cc], curr_inds[cc]]).flatten()) # all trials for current cell comparison

                
                print("# - - - - - - - calculating neural RDMs for WITHIN trial time periods - - - - - - - #")
                if os.path.exists( os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_within_trial_RDM.npy") ):
                    full_RDM = np.load(os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_within_trial_RDM.npy"))
                else:
                    rsa_results = Parallel(n_jobs=10, verbose=2)( delayed(neural_dist_withinTrial_ctd)(ff, np.squeeze(tfr_data_norm[:,:,ff,:]), times) for ff in range(tfr_data_norm.shape[2]) )
                    #rsa_results = Parallel(n_jobs=tfr_data_norm.shape[2], verbose=2)( delayed(neural_dist_withinTrial_ctd)(ff, np.squeeze(tfr_data_norm[:,:,ff,:]), times) for ff in range(tfr_data_norm.shape[2]) )
                    # results keys: 'rdm', 'ff'  
                    full_RDM = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[2], rsa_results[0]['rdm'].shape[-1], rsa_results[0]['rdm'].shape[-1] ) ) * np.nan # [trials x freq x section x section]
                    for f in range(tfr_data.shape[2]):
                        full_RDM[:,f,:,:] = rsa_results[f]['rdm']
                    np.save(os.path.join(output_path, 'time_freq', dkey, 'decoding_all_chans', f"sub-{sub}_epoch-{epoch}_within_trial_RDM.npy"), full_RDM)
                #rdm_all_subjs.append(full_RDM)
                #rdm5d[sidx, :,:,:,:] = full_RDM
                
                # rdm[f].append(full_RDM) # add rdm to current subejct list
                # -- running stats for each cell in the 24x24 time_section matrix, trials as observations
                upper_sect_inds = np.triu_indices( full_RDM.shape[-1], k=1 ) # upper triangle for 24 x 24 RDM
                for f in range(tfr_data.shape[2]):
                    if sidx==0:
                        rdm[f] = {}
                    prev_inds = np.arange(full_RDM.shape[-1] -1) # s-s: 1-2, 2-3, ..., 23-24 (length = 23)
                    curr_inds = np.arange(full_RDM.shape[-1] -1)+1 # s-s: 1-2, 2-3, ..., 23-24 (length = 23)   
                    for cc in range(int(len(prev_inds))):
                        if sidx==0:
                            rdm[f][cc] = [np.squeeze(full_RDM[1:, f, prev_inds[cc], curr_inds[cc]]).flatten()] # all trials for current cell comparison
                        else:
                            rdm[f][cc].append(np.squeeze(full_RDM[1:, f, prev_inds[cc], curr_inds[cc]]).flatten()) # all trials for current cell comparison

                    # print('full rdm', full_RDM[1:, f, prev_inds[cc], curr_inds[cc]].flatten().shape)
                    # print('jP',len(np.asarray(jP).flatten()) )
                    # print('sM',len(np.asarray(sM).flatten()) )
                    # print('cM',len(np.asarray(cM).flatten()) )
                    # print('tM',len(np.asarray(tM).flatten()) )
                    # print('eM',len(np.asarray(eM).flatten()) )
                    # print('rdm',len(np.asarray(rdm[f][cc]).flatten()) ) # should be trials 2 - N for current time_section comparison and freq bin
                    # print('MEC',len(np.asarray(mec).flatten()) )
                    # print('ss',len(np.asarray(ss).flatten()))
                    # "c"+2
                # RDM_wT = np.ones( (tfr_data_norm.shape[0], tfr_data_norm.shape[3], tfr_data_norm.shape[3],  tfr_data_norm.shape[2]) ) * np.nan
                # for trl in range(tfr_data_norm.shape[0]):
                #     if np.isnan(tfr_data_norm[trl,1,1,1]):
                #         continue # don't waste time on NaN trials
                #     for f in range(tfr_data_norm.shape[2]):
                #         for t_p in range(tfr_data_norm.shape[3]):
                #             for t_c in range(tfr_data_norm.shape[3]):
                #                 RDM_wT[trl, f, t_p, t_c] = 1 - np.corrcoef( tfr_data_norm[trl,:,f,t_p], tfr_data_norm[trl,:,f,t_c] )
                # upper_tri_inds_wT = np.tril_indices(RDM_wT.shape[0], k=-1)
                # rdm.append(RDM_wT[upper_tri_inds_wT])

                # c_predicted_proba = np.load(output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP__predicted_proba.npy')# dims: trials x 4 x freq x time
            
            
            
            print("# - - - - - - - stats for neural RDMs for within trial time periods - - - - - - - #")
            upper_sect_inds = np.triu_indices( full_RDM.shape[-1], k=1 ) # upper triangle for 24 x 24 RDM
            for f in range(tfr_data_norm.shape[2]):
                # running stats for each cell in the 24x24 time_section matrix, trials as observations
                prev_inds = np.arange(tfr_data_norm.shape[0]-1) # trial 1-2, 2-3, ..., 23-24 (length = 23)
                curr_inds = np.arange(tfr_data_norm.shape[0]-1)+1 # trial 1-2, 2-3, ..., 23-24 (length = 23)
                for cc in range(int(len(prev_inds))):
                    # for each cell representing time_section comparison
                    try:
                        tmp_df = pd.DataFrame( {'jP':np.asarray(jP).flatten(), 
                                                'sM':np.asarray(sM).flatten(), 
                                                'cM':np.asarray(cM).flatten(), 
                                                'tM':np.asarray(tM).flatten(), 
                                                'eM':np.asarray(eM).flatten(), 
                                                'rdm': np.asarray(rdm[f][cc]).flatten(), # should be trials 2 - N for current time_section comparison and freq bin
                                                'MEC':np.asarray(mec).flatten(), 
                                                'ss':np.asarray(ss).flatten()} )
                    except:
                        print('full rdm', np.squeeze(full_RDM[1:, f, prev_inds[cc], curr_inds[cc]]).flatten().shape)
                        print('jP',len(np.asarray(jP).flatten()) )
                        print('sM',len(np.asarray(sM).flatten()) )
                        print('cM',len(np.asarray(cM).flatten()) )
                        print('tM',len(np.asarray(tM).flatten()) )
                        print('eM',len(np.asarray(eM).flatten()) )
                        print('rdm',len(np.asarray(rdm[f][cc]).flatten()) ) # should be trials 2 - N for current time_section comparison and freq bin
                        print('MEC',len(np.asarray(mec).flatten()) )
                        print('ss',len(np.asarray(ss).flatten()))
                    clean_df = tmp_df.dropna()
                    clean_df = clean_df[clean_df['MEC']==1]
                    
                    model = smf.mixedlm("rdm ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit()
                    if f==0:
                        summary_df = make_stats_dict(freqs[f], model)
                    else:
                        summary_df_p12 = pd.concat([summary_df, make_stats_dict(freqs[f], model)], ignore_index=True)
                        
                    summary_df.to_csv(os.path.join(output_path,f"time_freq/{dkey}/RSA/RSA_epoch-{epoch}_rdm-p{prev_inds[cc]}{curr_inds[cc]}_model-sMcMtMeM_summary.csv",))
                    
            
            # # RT version
            # tmp_df = pd.DataFrame( {'jP':np.asarray(jP).flatten(), 
            #                             'sM':np.asarray(sM).flatten(), 
            #                             'cM':np.asarray(cM).flatten(), 
            #                             'tM':np.asarray(tM).flatten(), 
            #                             'zD':np.asarray(zD).flatten(), 
            #                             'MEC':np.asarray(mec).flatten(), 
            #                             'ss':np.asarray(ss).flatten()} ) 


            # c_predicted_proba = np.load(output_path+'time_freq/'+dkey+'/decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__jointP__predicted_proba.npy')# dims: trials x 4 x freq x time
            # cue_proba = np.nanmean(c_predicted_proba[:,:,:,cue_time_pts], axis=3)
            # probe_proba = np.nanmean(c_predicted_proba[:,:,:,probe_time_pts], axis=3)
            
            # print("# - - - - - - - stats for adjacent trial neural RDMs - - - - - - - #")
            # for idx, f in enumerate(range(tfr_data_norm.shape[2])):
            #     # put lower triangles into data frame
            #     tmp_df = pd.DataFrame( {'jP':np.asarray(jP).flatten(), 
            #                             'sM':np.asarray(sM).flatten(), 
            #                             'cM':np.asarray(cM).flatten(), 
            #                             'tM':np.asarray(tM).flatten(), 
            #                             'eM':np.asarray(eM).flatten(), 
            #                             'rdmC': np.asarray(rdmC[f]).flatten(),
            #                             'rdmP': np.asarray(rdmP[f]).flatten(),
            #                             'MEC':np.asarray(mec).flatten(), 
            #                             'ss':np.asarray(ss).flatten()} )
            #     clean_df = tmp_df.dropna()
            #     clean_df = clean_df[clean_df['MEC']==1]
                
            #     model = smf.mixedlm("rdmC ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     print(f"model results for epoch {epoch} freq {freqs[f]} from 0ms - 1000ms ... and eq: dm ~ sM + cM + tM + eM")
            #     print(model.summary())
            #     if idx==0:
            #         summary_df_p1 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p1_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p1 = pd.concat([summary_df_p1, summary_df_p1_new_row], ignore_index=True)
                
            #     model = smf.mixedlm("rdmP ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     print(f"model results for epoch {epoch} freq {freqs[f]} from 1500ms - 2500ms ... and eq: dm ~ sM + cM + tM + eM")
            #     print(model.summary())
            #     if idx==0:
            #         summary_df_p2 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p2_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p2 = pd.concat([summary_df_p2, summary_df_p2_new_row], ignore_index=True)
            
            # summary_df_p1.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p1_model-sMcMtMeM_summary.csv",))
            # summary_df_p2.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p2_model-sMcMtMeM_summary.csv",))
            
            # print("# - - - - - - - stats for neural RDMs for within trial time periods - - - - - - - #")
            # for idx, f in enumerate(range(tfr_data_norm.shape[2])):
            #     # put lower triangles into data frame
            #     tmp_df = pd.DataFrame( {'jP':np.asarray(jP).flatten(), 
            #                             'sM':np.asarray(sM).flatten(), 
            #                             'cM':np.asarray(cM).flatten(), 
            #                             'tM':np.asarray(tM).flatten(), 
            #                             'eM':np.asarray(eM).flatten(), 
            #                             'rdm12': np.asarray(rdm12[f]).flatten(),
            #                             'rdm13': np.asarray(rdm13[f]).flatten(),
            #                             'rdm14': np.asarray(rdm14[f]).flatten(),
            #                             'rdm15': np.asarray(rdm15[f]).flatten(),
            #                             'rdm16': np.asarray(rdm16[f]).flatten(),
            #                             'rdm23': np.asarray(rdm23[f]).flatten(),
            #                             'rdm24': np.asarray(rdm24[f]).flatten(),
            #                             'rdm25': np.asarray(rdm25[f]).flatten(),
            #                             'rdm26': np.asarray(rdm26[f]).flatten(),
            #                             'rdm34': np.asarray(rdm34[f]).flatten(),
            #                             'rdm35': np.asarray(rdm35[f]).flatten(),
            #                             'rdm36': np.asarray(rdm36[f]).flatten(),
            #                             'rdm45': np.asarray(rdm45[f]).flatten(),
            #                             'rdm46': np.asarray(rdm46[f]).flatten(),
            #                             'rdm56': np.asarray(rdm56[f]).flatten(),
            #                             'MEC':np.asarray(mec).flatten(), 
            #                             'ss':np.asarray(ss).flatten()} )
            #     clean_df = tmp_df.dropna()
            #     clean_df = clean_df[clean_df['MEC']==1]
                
            #     model = smf.mixedlm("rdm12 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit()
            #     if idx==0:
            #         summary_df_p12 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p12_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p12 = pd.concat([summary_df_p12, summary_df_p12_new_row], ignore_index=True)
                
            #     model = smf.mixedlm("rdm13 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p13 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p13_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p13 = pd.concat([summary_df_p13, summary_df_p13_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm14 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit()
            #     if idx==0:
            #         summary_df_p14 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p14_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p14 = pd.concat([summary_df_p14, summary_df_p14_new_row], ignore_index=True)
                
            #     model = smf.mixedlm("rdm15 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p15 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p15_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p15 = pd.concat([summary_df_p15, summary_df_p15_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm16 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p16 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p16_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p16 = pd.concat([summary_df_p16, summary_df_p16_new_row], ignore_index=True)
                    
                
            #     model = smf.mixedlm("rdm23 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p23 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p23_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p23 = pd.concat([summary_df_p23, summary_df_p23_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm24 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit()
            #     if idx==0:
            #         summary_df_p24 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p24_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p24 = pd.concat([summary_df_p24, summary_df_p24_new_row], ignore_index=True)
                
            #     model = smf.mixedlm("rdm25 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p25 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p25_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p25 = pd.concat([summary_df_p25, summary_df_p25_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm26 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p26 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p26_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p26 = pd.concat([summary_df_p26, summary_df_p26_new_row], ignore_index=True)
                    
                
            #     model = smf.mixedlm("rdm34 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit()
            #     if idx==0:
            #         summary_df_p34 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p34_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p34 = pd.concat([summary_df_p34, summary_df_p34_new_row], ignore_index=True)
                
            #     model = smf.mixedlm("rdm35 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p35 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p35_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p35 = pd.concat([summary_df_p35, summary_df_p35_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm36 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p36 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p36_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p36 = pd.concat([summary_df_p36, summary_df_p36_new_row], ignore_index=True)
                
                
            #     model = smf.mixedlm("rdm45 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p45 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p45_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p45 = pd.concat([summary_df_p45, summary_df_p45_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm46 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p46 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p46_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p46 = pd.concat([summary_df_p46, summary_df_p46_new_row], ignore_index=True)
                    
            #     model = smf.mixedlm("rdm56 ~ sM + cM + tM + eM", data=clean_df, groups=clean_df["ss"]).fit() # jP + 
            #     if idx==0:
            #         summary_df_p56 = make_stats_dict(freqs[f], model)
            #     else:
            #         summary_df_p56_new_row = make_stats_dict(freqs[f], model)
            #         summary_df_p56 = pd.concat([summary_df_p56, summary_df_p56_new_row], ignore_index=True)
            
            # summary_df_p12.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p12_model-sMcMtMeM_summary.csv",))
            # summary_df_p13.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p13_model-sMcMtMeM_summary.csv",))
            # summary_df_p14.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p14_model-sMcMtMeM_summary.csv",))
            # summary_df_p15.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p15_model-sMcMtMeM_summary.csv",))
            # summary_df_p16.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p16_model-sMcMtMeM_summary.csv",))
            
            # summary_df_p23.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p23_model-sMcMtMeM_summary.csv",))
            # summary_df_p24.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p24_model-sMcMtMeM_summary.csv",))
            # summary_df_p25.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p25_model-sMcMtMeM_summary.csv",))
            # summary_df_p26.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p26_model-sMcMtMeM_summary.csv",))
            
            # summary_df_p34.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p34_model-sMcMtMeM_summary.csv",))
            # summary_df_p35.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p35_model-sMcMtMeM_summary.csv",))
            # summary_df_p36.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p36_model-sMcMtMeM_summary.csv",))
            
            # summary_df_p45.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p45_model-sMcMtMeM_summary.csv",))
            # summary_df_p46.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p46_model-sMcMtMeM_summary.csv",))
            
            # summary_df_p56.to_csv(os.path.join(output_path,f"time_freq/{dkey}/decoding_all_chans/RSA_epoch-{epoch}_rdm-p56_model-sMcMtMeM_summary.csv",))
            
            
            
                
                
                




                        
    if args.ttest:
        # ---- generate subject list for group stats
        subid_list = ["10083","10263","10376","10382","10384",
                    "10511","10513","10517","10518","10522",
                    "10526","10530","10693","10695","10697",
                    "10701","10704","10705","10731","10791",
                    "10844","10847","10848","10854","10856",
                    "11019","11020","11023","11024","11033",
                    "11036","11037","11039","11051","11053",
                    "11054","11058","11063"] # 38 subjects
        color_bar_dict = {'tvalue':{'vmin':-3, 'vmax':3, 'center':0, 'palette':'coolwarm'}, 'pvalue':{'vmin':0, 'vmax':0.1, 'center':0.05, 'palette':'coolwarm_r'}}
        
        # ---- load group files
        for dkey in ['1HzCopy']: # ,'OrigData']:
            
            for epoch in ['feed']: # ['cue', 'stim', 'feed', 'resp']:
                # -- quick downsample and calc tfr so that we can save out a downsampled version of results
                epch = mne.read_epochs(os.path.join(output_path, "preproc", f"ICA_{dkey}", f"sub-{subid_list[0]}_task-Quantum_{epoch}_eeg-epo.fif"))
                epch.info['bads']=[] # make sure no channels are marked as bad
                epch.drop_bad() # MAYBE DELETE ???
                epch_512div4 = epch.copy().resample(sfreq=64)# downsample!! 512/4 = 128
                freqs_fd = np.logspace(*np.log10([1, 30]), num=30) # made up is fine since it'll be replaced below
                n_cycles = np.logspace(*np.log10([3, 12]), num=30)
                tfr_fd = tfr_morlet(mirror_evoke(epch_512div4), freqs=freqs_fd,  n_cycles=n_cycles, average=False, use_fft=True, return_itc=False, decim=8, n_jobs=12)
                tfr_fd = tfr_fd.crop(tmin = -.75, tmax = 2.75) #trial by chn by freq by time, chop at 1.5s
                tfr_fd = tfr_fd.average()
                times_fd = tfr_fd.times.round(2) #np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-64Hz.npy')) # downsample!! 512/8 = 64
                
                # -- load one subj tfr for plots
                tfr = mne.time_frequency.read_tfrs(os.path.join(output_path, 'time_freq', dkey, f"sub-{subid_list[0]}_epoch-{epoch}__tfr.h5"))
                freqs = np.logspace(*np.log10([1, 40]), num=30) # redfine with the real numbers quick
                #times = np.load((output_path+'/time_freq/'+dkey+'/chan_level_outputs/epoch-'+epoch+'__times-512Hz.npy'))
                times = tfr.times.round(2)
                
                # vertical line details
                if epoch=='cue':
                    onset_pts = [0, 1.5]
                    offset_pts = [1.0]
                else:
                    onset_pts = [0]
                    offset_pts = [1.25]
                
                for to_predict in ["state"]: #, "state", "task", "color", "entropy", "jointP"]:  # entropy [args.to_predict]
                    
                    for cond in ['incorrect','correct']:
                    
                        # -- create an array to fill in later    
                        r_maps = np.ones((tfr.shape[2], tfr.shape[3], tfr.shape[3], len(subid_list))) * np.nan # dims: freq x time x time x subject
                        r_maps_clust = np.ones((len(subid_list), tfr.shape[2], tfr.shape[3], tfr.shape[3])) * np.nan # dims: subject x freq x time x time
                        
                        print('-------')
                        print("loading in full results to generate plots...")
                        print('-------')
                        for idx, sub in enumerate(subid_list):
                            # c_trial_prob = [freq, time, permutation_num]
                            if to_predict != "jointP":
                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__cond-'+cond+'__'+to_predict+'__r.npy'))
                                c_popmean = 0
                                # plotting vars
                                c_vmin = -.25
                                c_vmax = .25
                                c_center = 0
                            else:
                                c_trial_prob = np.load((output_path+'time_freq/'+dkey+'/crosstemporal_decoding_all_chans/sub-'+sub+'__epoch-'+epoch+'__cond-'+cond+'__'+to_predict+'__accuracy.npy'))
                                c_popmean = 0.25 # chance level
                                # plotting vars
                                c_vmin = .15
                                c_vmax = .35
                                c_center = 0.25
                            
                            # c_trial_prob dims: freq x time(train) x time(test)
                            c_trial_prob = np.squeeze(c_trial_prob) # reduce to [freq, time] ... 2D
                            r_maps[:, :, :, idx] = c_trial_prob # dims:  freq x time x time x subject
                            r_maps_clust[idx, :, :, :] = c_trial_prob # dims:  subject x freq x time x time
                        
                        
                        name_list = ['Delta-1','Delta-2','Delta-3', 'Theta-1','Theta-2', 'Alpha-1','Alpha-2','Alpha-3', 'Beta-1','Beta-2','Beta-3','Beta-4']
                        for idx, freq_r in enumerate([[1,1.5],[1.5,2.5],[2.5,4], [4,6],[6,8], [8,10],[10,12],[12,14], [14,18],[18,22],[22,28],[30,36]]):
                            r_maps_tmp = np.squeeze( np.mean( r_maps[((freqs>=freq_r[0])&(freqs<freq_r[1])), :,:, :], axis=0 ) ) # old dims: freq x time x time x subj
                            r_maps_clust_tmp = np.squeeze( np.mean( r_maps_clust[:, ((freqs>=freq_r[0])&(freqs<freq_r[1])), :,:], axis=1 ) ) - c_popmean # old dims: freq x time x time x subj
                            
                            # ---- loop through each freq and time
                            r_group_stats = np.ones((tfr.shape[3], tfr.shape[3], 2)) * np.nan # dims: time x time x t=0|p=1
                            for t in range(len(times)): # train
                                for tt in range(len(times)): # test
                                    r_group_stats[t,tt,0], r_group_stats[t,tt,1] = stats.ttest_1samp(r_maps_tmp[t,tt,:], popmean=c_popmean, nan_policy='omit')
                            
                            print("saving out group averaged files for ", to_predict," and ", epoch," now")
                            np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__cond-{cond}__{to_predict}__tvals.npy"), r_group_stats[:,:,0])
                            np.save(os.path.join(output_path,'time_freq',dkey,'crosstemporal_decoding_all_chans',f"GroupAnalysis-{len(subid_list)}__epoch-{epoch}__{name_list[idx]}__cond-{cond}__{to_predict}__pvals.npy"), r_group_stats[:,:,1])
                            
                            
                            # ---- get cluster mask for XX
                            # M2 = np.ones((len(subid_list), tfr.shape[3], tfr.shape[3])) * c_popmean # set up as all 0 to see if values differ from 0
                            # mask, mat = matrix_permutation(r_maps_clust_tmp, M2, threshold=1.96, p=0.05, ttest=True) # pretty sure mask==1 is sig.
                            n_permutations = 10000 #10000
                            threshold_tfce = dict(start=0, step=0.2)
                            t_tfce, c, p_tfce, _ = permutation_cluster_1samp_test(
                                                                                    r_maps_clust_tmp,
                                                                                    n_jobs=50,
                                                                                    threshold=threshold_tfce,
                                                                                    tail = 1,
                                                                                    adjacency=None,
                                                                                    n_permutations=n_permutations,
                                                                                    out_type="mask",
                                                                                )
                            print("POS min ", p_tfce.min(), " POS max ", p_tfce.max())
                            usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                            c = np.asarray(c)
                            mask1 = c[usable_c,:,:]
                            if p_tfce.min() > 0.05:
                                mask1 = np.zeros((tfr.shape[3], tfr.shape[3]))
                            else:
                                mask1 = np.sum( mask1, axis=0) # True=1, False=0
                                mask1 = np.where(mask1>0, 1, 0)
                            threshold_tfce = dict(start=0, step=-0.2)
                            t_tfce2, c2, p_tfce2, _ = permutation_cluster_1samp_test(
                                                                                    r_maps_clust_tmp,
                                                                                    n_jobs=50,
                                                                                    threshold=threshold_tfce,
                                                                                    tail = -1,
                                                                                    adjacency=None,
                                                                                    n_permutations=n_permutations,
                                                                                    out_type="mask",
                                                                                )
                            print("NEG min ", p_tfce.min(), " NEG max ", p_tfce.max())
                            usable_c = p_tfce <= 0.05 # p_tfce shape shoudl be 10800
                            c = np.asarray(c)
                            mask2 = c[usable_c,:,:]
                            if p_tfce.min() > 0.05:
                                mask2 = np.zeros((tfr.shape[3], tfr.shape[3]))
                            else:
                                mask2 = np.sum( mask2, axis=0) # True=1, False=0
                                mask2 = np.where(mask2>0, 1, 0)
                                
                            mask = np.where((mask1+mask2)>0, 1, 0)
                            
                            # -- save out mask details real quick for troubleshooting
                            plot_df = pd.DataFrame(mask, index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap="icefire", vmin=c_vmin, vmax=c_vmax, center=c_center) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title("Group Stats - mask")
                            ax.invert_yaxis()
                            # downsample tick labels (should only have to do this once)
                            ticks = ax.get_xticks()
                            labels = ["" for _ in ax.get_xticklabels()] # Start with blank labels
                            for i in range(0, len(ticks), 26):
                                if i < len(ticks):
                                    labels[i] = ax.get_xticklabels()[i].get_text()
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            # now show and save
                            plt.show()
                            plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__clustmask__plot.png'))
                            plt.close()
                            
                            mask = 1 - mask
                            
                            for sidx, c_stat in enumerate(['tvalue','pvalue']):
                                # ---- make group stats plots
                                plot_df = pd.DataFrame(r_group_stats[:,:,sidx], index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                                ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap=color_bar_dict[c_stat]['palette'], vmin=color_bar_dict[c_stat]['vmin'], vmax=color_bar_dict[c_stat]['vmax'], center=color_bar_dict[c_stat]['center']) 
                                ax.invert_yaxis()
                                plt.xlabel("time point (test)")
                                plt.ylabel("time point (train)")
                                plt.title(f"Group Stats - {c_stat}")
                                ax.set_xticks(ticks[::26])
                                ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                                ax.set_yticks(ticks[::26])
                                ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                                # add lines representing onsets and offsets
                                plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                for on in onset_pts:
                                    ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                    ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                for off in offset_pts:
                                    ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                    ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                plt.show()
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__'+c_stat+'__plot.png'))
                                plt.close()
                                
                                # -- do version with masked data to show only sig cluster
                                ax = sns.heatmap(plot_df, mask=mask, xticklabels=times, yticklabels=times, cmap="icefire", vmin=color_bar_dict[c_stat]['vmin'], vmax=color_bar_dict[c_stat]['vmax'], center=color_bar_dict[c_stat]['center']) 
                                ax.invert_yaxis()
                                plt.xlabel("time point (test)")
                                plt.ylabel("time point (train)")
                                plt.title(f"Group Stats - {c_stat} masked ")
                                ax.set_xticks(ticks[::26])
                                ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                                ax.set_yticks(ticks[::26])
                                ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                                # add lines representing onsets and offsets
                                plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                for on in onset_pts:
                                    ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                    ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                for off in offset_pts:
                                    ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                    ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                plt.show()
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__'+c_stat+'-masked__plot.png'))
                                plt.close()
                            
                            
                            # ---- make group stats plots
                            plot_df = pd.DataFrame(np.mean(r_maps_tmp,axis=2), index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                            ax = sns.heatmap(plot_df, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center) 
                            ax.invert_yaxis()
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title(f"Group Stats - correlation (r) values")
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__r__plot.png'))
                            else:
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy__plot.png'))
                            plt.close()
                            
                            # -- do version with masked data to show only sig cluster
                            ax = sns.heatmap(plot_df, mask=mask, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center) 
                            ax.invert_yaxis()
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title(f"Group Stats - correlation (r) values masked ")
                            ax.set_xticks(ticks[::26])
                            ax.set_xticklabels(labels[::26], rotation=45, ha='right')
                            ax.set_yticks(ticks[::26])
                            ax.set_yticklabels(labels[::26], rotation=45, ha='right')
                            # add lines representing onsets and offsets
                            plt.axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                            for on in onset_pts:
                                ax.axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                ax.axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                            for off in offset_pts:
                                ax.axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                ax.axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__r-masked__plot.png'))
                            else:
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy-masked__plot.png'))
                            plt.close()
                            
                            
                            # subect level plots all in one figure for quick glean of results
                            num_rows = 8
                            num_cols = 5
                            fig, ax = plt.subplots(nrows=num_rows, ncols=num_cols, sharex=True, sharey=True, figsize=(10*num_rows, 10*num_cols))
                            s_count = 0
                            for rr in range(num_rows):
                                for cc in range(num_cols):
                                    if s_count < len(subid_list):
                                        tmp_df = pd.DataFrame(r_maps_tmp[:,:,s_count], index=times, columns=times) # index(y)=rows(train) ... columns(x)=columns(test)
                                        sns.heatmap(tmp_df, xticklabels=times, yticklabels=times, cmap="coolwarm", vmin=c_vmin, vmax=c_vmax, center=c_center, ax=ax[rr][cc]) # sns.heatmap(c_trial_prob, vmin=-.25, vmax=.25, center=0, xticklabels=tfr.times, yticklabels=freqs)
                                        ax[rr][cc].set_title(subid_list[s_count])
                                        ax[rr][cc].invert_yaxis()
                                        ax[rr][cc].set_xticks(ticks[::26])
                                        ax[rr][cc].set_xticklabels(labels[::26], rotation=45, ha='right')
                                        ax[rr][cc].set_yticks(ticks[::26])
                                        ax[rr][cc].set_yticklabels(labels[::26], rotation=45, ha='right')
                                        # add lines representing onsets and offsets
                                        ax[rr][cc].axline((0,0), slope=1, color='k', linewidth=1, linestyle='--', alpha=0.25)
                                        for on in onset_pts:
                                            ax[rr][cc].axhline(y=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                            ax[rr][cc].axvline(x=np.where(times == on)[0], color='white', linewidth=1, linestyle='--', alpha=0.75) # 
                                        for off in offset_pts:
                                            ax[rr][cc].axhline(y=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                            ax[rr][cc].axvline(x=np.where(times == off)[0], color='grey', linewidth=1, linestyle='--', alpha=0.75)
                                        s_count += 1
                            plt.xlabel("time point (test)")
                            plt.ylabel("time point (train)")
                            plt.title("Group Stats - correlation (r) values")
                            plt.tight_layout()
                            plt.show()
                            if to_predict != "jointP":
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats-'+str(len(subid_list))+'subjs__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__r__plot.png'))
                            else:
                                plt.savefig((output_path+'/time_freq/'+dkey+'/crosstemporal_decoding_all_chans/GroupStats__epoch-'+epoch+'__'+name_list[idx]+'__cond-'+cond+'__'+to_predict+'__accuracy__plot.png'))
                            plt.close()
                                
