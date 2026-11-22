from datasets import load_dataset
import requests
import json
import time
import logging
import os
import scipy
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import string
import pandas as pd
from scipy.stats import binom, chi2
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu
from itertools import combinations
import matplotlib.pyplot as plt
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BenchLLMClient:
    def __init__(self,server_url,wiki_path="./wikitext-2-raw/wiki.test.raw"):
        self.model_id=None
        self.server_type=None
        self.wiki_path=wiki_path
        self.amount_samples=200 # tune parameter if ppl list is empty
        # self.dataset=load_dataset("hotpotqa/hotpot_qa", "fullwiki")
        self.results={
                        'answers':[],
                        'ppl':[],
                        'flips':[],
                        'prompt_per_second':[],
                        'predicted_per_second':[]
                    }
        self.server_url=server_url
    
    def start_server(self,model_id):
        self.model_id=model_id
        self.server_type="llama.cpp" if "gguf" in self.model_id else "gptqmodel"
        headers = {"Content-Type": "application/json"}
        data={"model_id":model_id,"server_type":self.server_type,"status":"start"}
        requests.post(f'{self.server_url}/server_setup',headers=headers,json=data)
        logger.info(f"start server {model_id} with {self.server_type} framework")
        # wait for response setup?
        if self.server_type=="llama.cpp":
            self.temperature=0.8
            self.repetition_penalty=1
            self.max_tokens=64
        else:
            self.temperature=0 # greedy
            self.repetition_penalty=1
            self.max_tokens=64
    
    def stop_server(self):
        headers = {"Content-Type": "application/json"}
        data={"server_type":self.server_type,"status":"stop"}
        requests.post(f'{self.server_url}/server_setup',headers=headers,json=data)
        self.model_id=None
        self.server_type=None
        self.results={'ppl':[],'flips':[],'prompt_per_second':[],'predicted_per_second':[],'answers':[]}
        
    def generate_questions(self):
        golden_dataset=[]
        for i in range(self.amount_samples):
            logger.info(i)
            row = self.dataset['validation'][i]
            golden_dataset.append({'user_question': \
                                f"Question context: {" ".join(row['context']['title'])}. \
                                Answer my question: {row['question']}. Correct answer:",
                                'golden_answer':row['answer']}
                                )
        os.makedirs(os.path.dirname(f'./golden_dataset.json'), exist_ok=True)
        with open(f'./golden_dataset.json','w') as json_file:
            json.dump(golden_dataset,json_file,indent=2)
    
    def llm_as_judge():
        # call imported function
        ...
    
    def bench_speed(self):
        headers = {"Content-Type": "application/json"}

        for i in range(self.amount_samples):
            logger.info(i)
            row = self.dataset['validation'][i]
            conversation = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant"
                },
                {
                    "role": "user",
                    "content": "Hello"
                },
                {
                    "role": "assistant",
                    "content": "Hello! How can I assist you today?"
                },
                {
                    "role": "user",
                    "content": f"Question context: {" ".join(row['context']['title'])}. \
                                Answer my question: {row['question']}. Correct answer:"
                },
            ]
            
            data = {
                "messages": conversation,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "repetition_penalty":self.repetition_penalty,
            }
            
            response = requests.get(f"{self.server_url}/bench_v1_chat_completions", 
                                    headers=headers, 
                                    json=data).json()
            
            # save stats
            logger.info(response)
            answer = response['chat']['content']
            self.results['answers'].append(answer)
            self.results['prompt_per_second'].append(response['prompt_per_second'])
            self.results['predicted_per_second'].append(response['predicted_per_second'])
    
    def bench_perplexity(self):
        # Setup data
        with open(self.wiki_path) as f:
            raw_texts = f.readlines()
        
        texts = []
        for line in raw_texts:
            if len(line) > 100:
                texts.append(line[:8000])
        
        data = {
            "texts": texts[:self.amount_samples],
            "amount": self.amount_samples
        }
        
        logger.info("start ppl")
        try:
            response = requests.post(  # Changed to POST
                f"{self.server_url}/bench_perplexity",
                json=data,
            )
            response.raise_for_status()  # Raise exception for bad status codes
            result = response.json()
            logger.info("end ppl")
            self.results['ppl']=result
        except requests.exceptions.Timeout:
            logger.info("Request timed out after 300 seconds")
        except requests.exceptions.RequestException as e:
            logger.info(f"Request failed: {e}")
            if hasattr(e.response, 'text'):
                logger.info(f"Response: {e.response.text}")
    
    def save_to_file(self,filename):
        os.makedirs(os.path.dirname(f'./{filename}.json'), exist_ok=True)
        with open(f'./{filename}.json','w') as json_file:
            json.dump(self.results,json_file,indent=2)
    
    def preprocess(self,text):
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        stop_words.discard("yes")
        stop_words.discard("no")
        if not isinstance(text, str):
            text = str(text)
        
        # Lowercase
        text = text.lower()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove punctuation and stopwords, then lemmatize
        processed = set()
        for token in tokens:
            if token not in string.punctuation and token not in stop_words:
                processed.add(lemmatizer.lemmatize(token))
        
        return processed
    
    def calc_scores(self, candidate_answers, golden_df, metric='precision'):
        """
        candidate_answers: List of predicted answer strings
        golden_df: DataFrame with 'golden_answer' column
        metric: 'precision', 'recall', 'f1', or 'exact_match'
        """
        
        scores = []
        
        for i in range(len(candidate_answers)):
            cand_set = self.preprocess(candidate_answers[i])
            gold_set = self.preprocess(golden_df["golden_answer"][i])
            
            if not cand_set or not gold_set:
                scores.append(0.0)
                continue
            
            intersection = cand_set.intersection(gold_set)
            
            if metric == 'precision':
                # Proportion of candidate words that are correct
                score = len(intersection) / len(cand_set)
            elif metric == 'recall':
                # Proportion of golden words captured
                score = len(intersection) / len(gold_set)
            elif metric == 'f1':
                # Harmonic mean of precision and recall
                precision = len(intersection) / len(cand_set) if cand_set else 0
                recall = len(intersection) / len(gold_set) if gold_set else 0
                score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            elif metric == 'exact_match':
                # Exact match: 1.0 if candidate equals golden answer, else 0.0
                # Using the original strings (before preprocessing) for exact match
                cand_orig = candidate_answers[i].strip()
                gold_orig = golden_df["golden_answer"][i].strip()
                score = 1.0 if cand_orig == gold_orig else 0.0
            else:
                raise ValueError("metric must be 'precision', 'recall', 'f1', or 'exact_match'")
            
            scores.append(score)
        
        return scores
    
    def calc_categories(self, candidate_answers, golden_df):
        categories = []
        f1s=self.calc_scores(candidate_answers,golden_df,'f1')
        recalls=self.calc_scores(candidate_answers,golden_df,'recall')
        for i in range(len(candidate_answers)):
            cand_set = self.preprocess(candidate_answers[i])
            gold_set = self.preprocess(golden_df["golden_answer"][i])
            
            intersection = cand_set.intersection(gold_set)
            
            category="d_judge_fail"
            if len(candidate_answers[i])==0:
                category="d_empty"
            elif not cand_set or not gold_set:
                category="d_malformed"
            elif len(self.preprocess("question context answer").intersection(cand_set))>0:
                category="d_dataset_continuation"
            elif "?" in candidate_answers[i]:
                category="d_question_gen"
            elif len(intersection) / len(gold_set)==0:
                category="d_incorrect"
            elif recalls[i]>=0.6: # TODO: experiments
                category="d_correct"
            elif recalls[i]<0.6:
                category="d_no_final"
            categories.append(category)
            
        return categories
    
    def mcnemar_exact_pval(self, b: int, c: int) -> float:
        check_valid = lambda n: isinstance(n, int) or (isinstance(n, float) and n.is_integer())
        if not all(map(check_valid, [b, c])):
            raise ValueError("b and c must be integers!")
        
        n = int(b + c)
        if n == 0:
            return 1.0
            
        # The formula in the image is 2 * sum(i=b to n), which assumes b >= c.
        # To handle both cases symmetrically, we use the larger of b and c as the lower bound.
        k = max(int(b), int(c))
        
        # Calculate the exact binomial tail probability
        # binom.sf(k - 1, n, 0.5) gives P(X >= k) efficiently and stably
        tail_prob = binom.sf(k - 1, n, 0.5)
        
        # Multiply by 2 for the two-sided P-value, capped at 1.0
        pvalue = min(1.0, 2 * tail_prob)
        return pvalue
        
    def mcnemar_bowker_pval(self,categories_a, categories_b, return_stat=False):
        """
        McNemar-Bowker test for two paired categorical measurements.

        Parameters
        ----------
        categories_a : array-like, pd.Series, or single-column pd.DataFrame
            Category label for each sample under condition A
            (e.g. the no-treatment / no-pruning model).
        categories_b : array-like, pd.Series, or single-column pd.DataFrame
            Category label for each sample under condition B
            (e.g. the treatment model). Must be aligned sample-by-sample
            with `categories_a` (same length / same index).
        return_stat : bool, default False
            If True, also return (statistic, dof).

        Returns
        -------
        p_val : float
            P-value of the McNemar-Bowker test.
            (optionally also the chi-square statistic and degrees of freedom)
        """
        # --- coerce DataFrames to Series so we can line them up ---
        if isinstance(categories_a, pd.DataFrame):
            if categories_a.shape[1] != 1:
                raise ValueError("categories_a DataFrame must have exactly one column")
            categories_a = categories_a.iloc[:, 0]
        if isinstance(categories_b, pd.DataFrame):
            if categories_b.shape[1] != 1:
                raise ValueError("categories_b DataFrame must have exactly one column")
            categories_b = categories_b.iloc[:, 0]

        categories_a = pd.Series(categories_a).reset_index(drop=True)
        categories_b = pd.Series(categories_b).reset_index(drop=True)
        if len(categories_a) != len(categories_b):
            raise ValueError("the two inputs must have the same length")

        # --- build the k x k transition table ---
        transitions = pd.crosstab(categories_b, categories_a, colnames=["category"])

        # Square it: ensure every label appears on both axes.
        all_labels = transitions.index.union(transitions.columns)
        transitions = transitions.reindex(
            index=all_labels, columns=all_labels, fill_value=0
        )

        n_mat = transitions.to_numpy()
        k = n_mat.shape[0]

        # --- McNemar-Bowker statistic ---
        statistic = 0.0
        for a in range(k):
            for b in range(a + 1, k):
                n_ab = n_mat[a, b]
                n_ba = n_mat[b, a]
                denom = n_ab + n_ba
                if denom > 0:
                    statistic += (n_ab - n_ba) ** 2 / denom

        dof = k * (k - 1) // 2
        p_val = 1.0 - scipy.stats.chi2.cdf(statistic, dof)

        if return_stat:
            return p_val, statistic, dof
        return p_val

    def calc_bleu(self, series1, series2, weights=(0.25, 0.25, 0.25, 0.25), smoothing=True):
        import pandas as pd
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

        smoothie = SmoothingFunction().method1 if smoothing else None
        df = pd.DataFrame({"ref": series1, "hyp": series2})
        return df.apply(
            lambda row: float(
                sentence_bleu(
                    [row["ref"]],
                    row["hyp"],
                    weights=weights,
                    smoothing_function=smoothie,
                )
            ),
            axis=1,
        )
    
    def bootstrap_categorical(self, data, n_bootstrap=10000, ci=0.95):
        """
        Bootstrap confidence intervals for all category proportions
        """
        categories = np.unique(data)
        n = len(data)
        # Store bootstrap results for each category
        bootstrap_results = {cat: [] for cat in categories}
        
        for _ in range(n_bootstrap):
            sample = np.random.choice(data, size=n, replace=True)
            for cat in categories:
                bootstrap_results[cat].append((sample == cat).sum()/n)
        
        # Calculate CIs for each category
        alpha = 1 - ci
        results = {}
        
        for cat in categories:
            props = bootstrap_results[cat]
            results[cat] = {
                'proportion': np.mean(data == cat),
                'ci_lower': np.percentile(props, 100 * alpha/2),
                'ci_upper': np.percentile(props, 100 * (1 - alpha/2)),
                'se': np.std(props)
            }
        
        return results
    
    def analyze_transitions(self,pure_compressed_idx, no_prefix, curr_category, ref_json_name, treat_json_name,
                                            other_cats_list, dfs, ppls, precisions, recalls, raw_metrics_dfs, determenistic_categories, n, golden_df,i):
        """General function to compute differences in answers between any two categories"""
        no_compress_statistics=defaultdict(lambda:None)
        no_compress_transitions=defaultdict(lambda:None)
        
        curr_no_compress_category=dfs[pure_compressed_idx]['category']
        no_compress_crosstab=pd.crosstab(curr_category,curr_no_compress_category, colnames=["category"])
        no_compress_statistics=self.calc_category_acc(curr_category, curr_no_compress_category)
        no_compress_statistics={no_prefix+str(k):v for k,v in no_compress_statistics.items()}
        no_compress_statistics.update(no_compress_statistics)
        # mcnemar compared quant to no quant
        print("comparing treatment model",treat_json_name,f" to ({no_prefix}) no treatment model",ref_json_name)
        no_compress_transitions[no_prefix+"c_curr_c"]=no_compress_crosstab.get("CORRECT").get("CORRECT").item()
        no_compress_transitions[no_prefix+"c_curr_ic"]=no_compress_crosstab.get("CORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
        no_compress_transitions[no_prefix+"c_curr_other"]=no_compress_crosstab.get("CORRECT",pd.Series([0])).sum()-no_compress_transitions[no_prefix+"c_curr_c"]-no_compress_transitions[no_prefix+"c_curr_ic"]-no_compress_crosstab.get("CORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item()
        
        common_labels = no_compress_crosstab.index.intersection(no_compress_crosstab.columns)
        no_compress_transitions[no_prefix+"trace"]=sum(no_compress_crosstab.loc[label, label] for label in common_labels)
        no_compress_transitions[no_prefix+"ic_curr_c"]=no_compress_crosstab.get("INCORRECT",pd.Series([0])).get("CORRECT",pd.Series([0])).item()
        no_compress_transitions[no_prefix+"ic_curr_ic"]=no_compress_crosstab.get("INCORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
        no_compress_transitions[no_prefix+"ic_curr_other"]=no_compress_crosstab.get("INCORRECT",pd.Series([0])).sum()-no_compress_transitions[no_prefix+"ic_curr_c"]-no_compress_transitions[no_prefix+"ic_curr_ic"]-no_compress_crosstab.get("INCORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item()
        
        no_compress_transitions[no_prefix+"other_curr_c"]=(curr_no_compress_category.isin(other_cats_list) & (curr_category=="CORRECT")).sum()
        no_compress_transitions[no_prefix+"other_curr_ic"]=(curr_no_compress_category.isin(other_cats_list) & (curr_category=="INCORRECT")).sum()
        no_compress_transitions[no_prefix+"other_curr_other"]=(curr_no_compress_category.isin(other_cats_list)).sum()-no_compress_transitions[no_prefix+"other_curr_c"]-no_compress_transitions[no_prefix+"other_curr_ic"]-int((curr_no_compress_category.isin(other_cats_list) & (curr_category=="JUDGE_FAIL")).sum())
        no_compress_transitions[no_prefix+"judge_failed"]=((curr_no_compress_category=="JUDGE_FAIL") | (curr_category=="JUDGE_FAIL")).sum()
        
        no_compress_transitions[no_prefix+"p_val"]=self.mcnemar_exact_pval(int(no_compress_transitions[no_prefix+"c_curr_ic"]+no_compress_transitions[no_prefix+"c_curr_other"]),int(no_compress_transitions[no_prefix+"ic_curr_c"]+no_compress_transitions[no_prefix+"other_curr_c"])) # present=ic absent=c? change b and c? a=ic->ic also?
        no_compress_transitions[no_prefix+"ppl_diff"]=ppls[i]-ppls[pure_compressed_idx]
        
        # accuracy ci compared to no compression model
        no_compress_statistics[no_prefix+"a1"]=(curr_no_compress_category=="CORRECT").sum()/n
        no_compress_statistics[no_prefix+"a2"]=(curr_category=="CORRECT").sum()/n
        n1=len(golden_df) # precision was calculated for every response
        n2=len(golden_df) # precision was calculated for every response
        no_compress_statistics[no_prefix+"std_accuracy"]=(no_compress_statistics[no_prefix+"a1"]*(1-no_compress_statistics[no_prefix+"a1"]) \
            /n1 + no_compress_statistics[no_prefix+"a2"]*(1-no_compress_statistics[no_prefix+"a2"])/n2)**0.5
        
        # precision ci compared to no compression model
        no_compress_statistics[no_prefix+"tp1"]=sum(precisions[pure_compressed_idx])/n
        no_compress_statistics[no_prefix+"tp2"]=sum(precisions[i])/n
        n1=len(golden_df) # precision was calculated for every response
        n2=len(golden_df) # precision was calculated for every response
        no_compress_statistics[no_prefix+"std_precision"]=(no_compress_statistics[no_prefix+"tp1"]*(1-no_compress_statistics[no_prefix+"tp1"]) \
            /n1 + no_compress_statistics[no_prefix+"tp2"]*(1-no_compress_statistics[no_prefix+"tp2"])/n2)**0.5
        
        # recall ci compared to no compression model
        no_compress_statistics[no_prefix+"tr1"]=sum(recalls[pure_compressed_idx])/n
        no_compress_statistics[no_prefix+"tr2"]=sum(recalls[i])/n
        n1=len(golden_df) # recall was calculated for every response
        n2=len(golden_df) # recall was calculated for every response
        no_compress_statistics[no_prefix+"std_recall"]=(no_compress_statistics[no_prefix+"tr1"]*(1-no_compress_statistics[no_prefix+"tr1"]) \
            /n1 + no_compress_statistics[no_prefix+"tr2"]*(1-no_compress_statistics[no_prefix+"tr2"])/n2)**0.5
        
        no_compress_statistics[no_prefix+"delta_accuracy"]=sum(curr_category=="CORRECT")/n-sum(dfs[pure_compressed_idx]['category']=="CORRECT")/n
        no_compress_statistics[no_prefix+"delta_precision"]=sum(precisions[i])/n-sum(precisions[pure_compressed_idx])/n
        no_compress_statistics[no_prefix+"delta_recall"]=sum(recalls[i])/n-sum(recalls[pure_compressed_idx])/n
        
        # cmh test values
        no_compress_statistics[no_prefix+"cmh_a"]=(curr_category.isin(other_cats_list+["INCORRECT"])).sum()
        no_compress_statistics[no_prefix+"cmh_b"]=(curr_no_compress_category.isin(other_cats_list+["INCORRECT"])).sum()
        no_compress_statistics[no_prefix+"cmh_c"]=(curr_category=="CORRECT").sum()
        no_compress_statistics[no_prefix+"cmh_d"]=(curr_no_compress_category=="CORRECT").sum()
        
        # --- flips / instability metrics, keyed by prefix ---
        no_compress_statistics[no_prefix + "benefit flips"] = (
            (no_compress_transitions.get(no_prefix + "ic_curr_c", 0)
            + no_compress_transitions.get(no_prefix + "other_curr_c", 0)) / n
            if no_compress_transitions.get(no_prefix + "ic_curr_c") is not None else 0
        )

        no_compress_statistics[no_prefix + "harm flips"] = (
            (no_compress_transitions.get(no_prefix + "c_curr_ic", 0)
            + no_compress_transitions.get(no_prefix + "c_curr_other", 0)) / n
            if no_compress_transitions.get(no_prefix + "c_curr_ic") is not None else 0
        )

        no_compress_statistics[no_prefix + "flips"] = (
            (no_compress_transitions.get(no_prefix + "c_curr_ic", 0)
            + no_compress_transitions.get(no_prefix + "c_curr_other", 0)
            + no_compress_transitions.get(no_prefix + "ic_curr_c", 0)
            + no_compress_transitions.get(no_prefix + "other_curr_c", 0)) / n
            if all(no_compress_transitions.get(no_prefix + k) is not None for k in [
                "c_curr_ic", "c_curr_other", "ic_curr_c", "other_curr_c"]) else 0
        )

        no_compress_statistics[no_prefix + "instability"] = (
            (no_compress_transitions.get(no_prefix + "c_curr_ic", 0)
            + no_compress_transitions.get(no_prefix + "c_curr_other", 0)
            + no_compress_transitions.get(no_prefix + "ic_curr_c", 0)
            + no_compress_transitions.get(no_prefix + "ic_curr_other", 0)
            + no_compress_transitions.get(no_prefix + "other_curr_c", 0)
            + no_compress_transitions.get(no_prefix + "other_curr_ic", 0)) / n
            if all(no_compress_transitions.get(no_prefix + k) is not None for k in [
                "c_curr_ic", "c_curr_other", "ic_curr_c", "ic_curr_other",
                "other_curr_c", "other_curr_ic"]) else 0
        )

        # no_compress_statistics[no_prefix + "delta s_accuracy"] = (
        #     (dfs[i]['category'] == "CORRECT").sum() / n
        #     - (dfs[pure_compressed_idx]['category'] == "CORRECT").sum() / n
        # )

        no_compress_statistics[no_prefix + "delta d_accuracy"] = (
            determenistic_categories[i].count("d_correct") / n
            - determenistic_categories[pure_compressed_idx].count("d_correct") / n
            if pure_compressed_idx is not None else 0
        )

        no_compress_statistics[no_prefix + "bleu"] = (
            self.calc_bleu(raw_metrics_dfs[i]["normalized_answer"],
                        raw_metrics_dfs[pure_compressed_idx]["normalized_answer"]).mean()
            if pure_compressed_idx is not None else 1
        )

        no_compress_statistics[no_prefix + "ci precision"] = (
            f"{no_compress_statistics.get(no_prefix + 'tp2') - 1.96 * no_compress_statistics.get(no_prefix + 'std_precision'):.2f}"
            f"..{no_compress_statistics.get(no_prefix + 'tp2') + 1.96 * no_compress_statistics.get(no_prefix + 'std_precision'):.2f}"
            if no_compress_statistics.get(no_prefix + 'std_precision') else 0
        )

        no_compress_statistics[no_prefix + "ci recall"] = (
            f"{no_compress_statistics.get(no_prefix + 'tr2') - 1.96 * no_compress_statistics.get(no_prefix + 'std_recall'):.2f}"
            f"..{no_compress_statistics.get(no_prefix + 'tr2') + 1.96 * no_compress_statistics.get(no_prefix + 'std_recall'):.2f}"
            if no_compress_statistics.get(no_prefix + 'std_recall') else 0
        )

        no_compress_statistics[no_prefix + "mcnemar p"] = (
            str(f"{no_compress_transitions.get(no_prefix + 'p_val'):.2f}")
            if no_compress_transitions.get(no_prefix + "p_val") and no_compress_transitions.get(no_prefix + "p_val") < 0.1
            else ">"
        )   
        return no_compress_statistics, no_compress_transitions
        
    def compare_results(self, path_to_jsons, base_model_file_name, golden_path="./golden_dataset.json"):
        import pandas as pd
        from pathlib import Path
        def mean_std(series: pd.Series):
            if series is None or len(series) == 0:
                return "NaN"
            return series.mean(), series.std()
        
        json_files = [str(path) for path in Path(path_to_jsons).rglob("*.jsona")]
        # Find index of the base model
        base_model_idx = None
        for i, fname in enumerate(json_files):
            if fname == base_model_file_name:
                base_model_idx = i
                break
        if base_model_idx is None:
            raise ValueError(f"Base model file '{base_model_file_name}' not found in json_files")

        dfs = []
        golden_df=pd.read_json(golden_path)
        precisions=[]
        recalls=[]
        f1s=[]
        ems=[]
        ppls=[]
        determenistic_categories=[]
        n=len(golden_df["golden_answer"])
        for file in json_files:
            df = pd.read_json(file, orient='index')
            df = df.transpose()
            if df['ppl'].dtype==object: #todo remove if
                corrected = df['ppl'].str.extract(r'\](\d+\.?\d*)')
                corrected = corrected[0]  # Extract from DataFrame to Series
                mask = corrected.notna()
                df.loc[mask, 'ppl'] = corrected[mask]
                df['ppl'] = pd.to_numeric(df['ppl'], errors='coerce')
            # df[~np.isfinite(df['ppl'])]=df[np.isfinite(df['ppl'])].mean() 
            df['ppl'] = pd.to_numeric(df['ppl'])
            
            candidate_answers=df['answers']
            precisions.append(self.calc_scores(candidate_answers,golden_df,'precision'))
            recalls.append(self.calc_scores(candidate_answers,golden_df,'recall'))
            f1s.append(self.calc_scores(candidate_answers,golden_df,'f1'))
            ems.append(self.calc_scores(candidate_answers,golden_df,'exact_match'))
            if "gguf" in file:
                ppls.append(mean_std(pd.Series([df['ppl'][0]]))[0])
            else:
                ppls.append(mean_std(df['ppl'])[0])
            determenistic_categories.append(self.calc_categories(candidate_answers,golden_df))
            dfs.append(df)

        aggregated_metrics_df=[]
        aggregated_metrics_analysis_df=[]
        # calc bleu for normalized jsona
        raw_metrics_dfs=[]
        high_bleu_judge_consistency=[]
        for i in range(len(json_files)):
            raw_metrics_dfs.append(pd.read_json(f"../../out/raw_results/{Path(json_files[i]).name}",orient='records'))
        for i in range(len(json_files)):
            df = dfs[i]
            base_category = dfs[base_model_idx]['category']
            curr_category = df['category']
            
            raw_metrics_df=pd.concat([pd.DataFrame(list(zip(precisions[i],recalls[i],f1s[i],ems[i],determenistic_categories[i],
                                    [self.preprocess(strr) for strr in df['answers']],
                                    [self.preprocess(cand_strr).intersection(self.preprocess(gold_strr)) for cand_strr,gold_strr in \
                                        zip(df['answers'],golden_df['golden_answer'])]
                                    )),
                                    columns=["precision", "recall", "f1", "em", "d_category", "normalized_answer", "extracted answer"]),
                                    pd.DataFrame([f"https://huggingface.co/nothingisenough/{Path(json_files[i]).stem}"]*n,
                                    columns=["model_hf_url"]),
                                    df,
                                    golden_df
                                    ],
                                    axis=1)
            Path(f"../../out/raw_results").mkdir(parents=True,exist_ok=True)
            # extensive results on which figures in paper are build
            raw_metrics_df.to_json(f"../../out/raw_results/{Path(json_files[i]).name}",orient='records',indent=2)
            
            if "gguf" in json_files[i]:
                ppl_str = f"{df['ppl'][0]:.2f}+-nan"
            else:
                ppl_str = f"{mean_std(df['ppl'])[0]:.2f}+-{mean_std(df['ppl'])[1]:.2f}"
            prefill_str = f"{mean_std(df['prompt_per_second'])[0]:.2f}+-{mean_std(df['prompt_per_second'])[1]:.2f}"
            decode_str = f"{mean_std(df['predicted_per_second'])[0]:.2f}+-{mean_std(df['predicted_per_second'])[1]:.2f}"
            
            # base determenistic categories
            d_base_category = pd.Series(determenistic_categories[base_model_idx])
            d_curr_category = raw_metrics_df['d_category']
            d_base_transitions=pd.crosstab(d_curr_category, d_base_category)
            d_base_c_curr_c=d_base_transitions.get("d_correct").get("d_correct").item()
            d_base_c_curr_other=(d_base_category=="d_correct").sum()-d_base_c_curr_c
            common_labels = d_base_transitions.index.intersection(d_base_transitions.columns)
            d_base_trace = sum(d_base_transitions.loc[label, label] for label in common_labels)
            d_base_wrong_curr_wrong=d_base_trace-d_base_c_curr_c
            d_base_wrong_curr_other=n-(d_base_category=="d_correct").sum()-d_base_wrong_curr_wrong
            
            other_cats_list=["MALFORMED","EMPTY","NO_FINAL_ANSWER","QUESTION_GENERATED"]
            benefit_ci=self.bootstrap_categorical((base_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (curr_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})
            harm_ci=self.bootstrap_categorical((curr_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (base_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})
            churn_ci=self.bootstrap_categorical((base_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (curr_category=="CORRECT").to_numpy() ) \
                + (curr_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (base_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})

            # (base->pruning->quant) vs no compression steps (base)
            no_prune_quant_transitions=defaultdict(lambda:None)
            no_prune_quant_correlations=defaultdict(lambda:None)
            if i!=base_model_idx:
                no_prune_quant_correlations,no_prune_quant_transitions=self.analyze_transitions(
                    base_model_idx,"no_prune_quant_",curr_category,json_files[base_model_idx],json_files[i],
                    other_cats_list,dfs,ppls,precisions,recalls, raw_metrics_dfs, determenistic_categories, n,golden_df,i)
            
            # (base->pruning->quant) vs no compression step (base->quant)
            no_prune_transitions=defaultdict(lambda:None)
            no_prune_correlations=defaultdict(lambda:None)
            pure_quantized_idx=None
            if "sparsegpt" in json_files[i] or "wanda" in json_files[i]:
                pure_quantized=json_files[i].replace("unstructured_","").replace("sparsegpt_","").replace("wanda_","") \
                                            .replace("0.2_","").replace("0.5_","").replace("pruned","quantized")
                for j in range(len(json_files)):
                    if pure_quantized==json_files[j]:
                        pure_quantized_idx=j
                        if pure_quantized!=i and pure_quantized!=base_model_idx:
                            no_prune_correlations,no_prune_transitions=self.analyze_transitions(
                                pure_quantized_idx,"no_prune_",curr_category,json_files[pure_quantized_idx],json_files[i],
                                other_cats_list,dfs,ppls,precisions,recalls, raw_metrics_dfs, determenistic_categories,n,golden_df,i)
                            break
            
            # (base->pruning->quant) vs no compression step (base->prune)
            no_quant_transitions=defaultdict(lambda:None)
            no_quant_correlations=defaultdict(lambda:None)
            pure_pruned_idx=None
            if "sparsegpt" in json_files[i] or "wanda" in json_files[i]:
                q16_str="q16.gguf"
                pure_prune=Path(json_files[i]).name.replace("gptq_4",q16_str).replace("gptq_8",q16_str).replace("IQ4_XS", "q16").replace("Q8_0","q16")
                for j in range(len(json_files)):
                    if pure_prune==Path(json_files[j]).name:
                        pure_pruned_idx=j
                        if pure_pruned_idx!=i and pure_pruned_idx!=base_model_idx:
                            no_quant_correlations,no_quant_transitions=self.analyze_transitions(
                                pure_pruned_idx,"no_quant_",curr_category,json_files[pure_pruned_idx],json_files[i],
                                other_cats_list,dfs,ppls,precisions,recalls,raw_metrics_dfs, determenistic_categories, n,golden_df,i)
                            break
            
            name=Path(json_files[i]).name
            aggregated_metrics_df.append({
                "name": name,
                "ppl": ppl_str,
                "prefill": prefill_str,
                "decode": decode_str,
                "precision":sum(precisions[i])/n,
                "recall":sum(recalls[i])/n,
                "f1":sum(f1s[i])/n,
                "em":sum(ems[i])/n,
                "s_correct":(df['category']=="CORRECT").sum()/n,
                "s_incorrect":(df['category']=="INCORRECT").sum()/n,
                "s_malformed":(df['category']=="MALFORMED").sum()/n,
                "s_empty": (df['category']=="EMPTY").sum()/n,
                "s_no_final": (df['category']=="NO_FINAL_ANSWER").sum()/n,
                "s_question_gen": (df['category']=="QUESTION_GENERATED").sum()/n,
                "s_judge_fail": (df['category']=="JUDGE_FAIL").sum()/n,
                "d_correct":determenistic_categories[i].count("d_correct")/n,
                "d_incorrect": determenistic_categories[i].count("d_incorrect")/n,
                "d_malformed":determenistic_categories[i].count("d_malformed")/n,
                "d_empty": determenistic_categories[i].count("d_empty")/n,
                "d_no_final": determenistic_categories[i].count("d_no_final")/n,
                "d_question_gen": determenistic_categories[i].count("d_question_gen")/n,
                "d_dataset_cont":determenistic_categories[i].count("d_dataset_continuation")/n,
                "d_judge_fail": determenistic_categories[i].count("d_judge_fail")/n,
            })
            
            # collect high bleu score models
            for j in range(i+1,len(json_files)):
                # print(self.calc_bleu(raw_metrics_dfs[i]["normalized_answer"],raw_metrics_dfs[j]["normalized_answer"]).mean())
                if self.calc_bleu(raw_metrics_dfs[i]["normalized_answer"],raw_metrics_dfs[j]["normalized_answer"]).mean()>0.3:
                    # json_files[i], json_files[j] contains names of files
                    metrics=self.calc_category_acc(curr_category, dfs[j]['category'])
                    metrics["model1"]=json_files[i]
                    metrics["model2"]=json_files[j]
                    high_bleu_judge_consistency.append(metrics)
            
            aggregated_metrics_analysis_df.append({
                "name":name,
                
                "base ppl delta":ppls[i]-ppls[base_model_idx],
                "d base cor->cor": d_base_c_curr_c, #base to optimized
                "d base cor->other":d_base_c_curr_other,#base to optimized
                "d base wrong->other":d_base_wrong_curr_other,
                "d base wrong->wrong":d_base_wrong_curr_wrong,
                **no_prune_quant_transitions,
                **no_prune_quant_correlations,
                **no_prune_transitions,
                **no_prune_correlations,
                **no_quant_transitions,
                **no_quant_correlations,
            })

        aggregated_metrics_df = pd.DataFrame(aggregated_metrics_df).sort_values(by="name",key=lambda x: x.str[::-1]).reset_index(drop=True)
        analysis_df=pd.DataFrame(aggregated_metrics_analysis_df).sort_values(by="name",key=lambda x: x.str[::-1]).reset_index(drop=True)
        high_bleu_df=pd.DataFrame(high_bleu_judge_consistency)#.sort_values(by="model1",key=lambda x: x.str[::-1]).reset_index(drop=True)
        return aggregated_metrics_df, analysis_df, high_bleu_df
    
    def calc_corr(self, result_df):
        tmp_df = result_df.copy(deep=True)
        
        def extract_mean(value):
            if pd.isna(value) or value == 'NaN':
                return np.nan
            try:
                if isinstance(value, str) and '+-' in value:
                    return float(value.split('+-')[0])
                else:
                    return float(value)
            except (ValueError, AttributeError):
                return np.nan
        
        # Extract numeric values from string columns
        for col in result_df.columns:
            tmp_df[col] = tmp_df[col].apply(extract_mean)
        
        # Drop non-numeric columns
        cols_to_drop = ['method'] if 'method' in tmp_df.columns else []
        if 'p_value' in tmp_df.columns:
            cols_to_drop.append('p_value')
        if 'flips' in tmp_df.columns:
            cols_to_drop.append('flips')
        if 'fails' in tmp_df.columns:
            cols_to_drop.append('fails')
        
        tmp_df.drop(cols_to_drop, axis=1, inplace=True, errors='ignore')
        tmp_df = tmp_df.apply(pd.to_numeric, errors='coerce')
        
        return tmp_df.corr()
    
    def calc_category_acc(self, series1, series2):
        # normalize both series to uppercase
        s1 = series1.astype(str).str.upper()
        s2 = series2.astype(str).str.upper()

        ct = pd.crosstab(s2, s1)

        result = {}
        numerator   = ct.get("CORRECT", pd.Series(dtype=int)).get("CORRECT", 0)
        denominator = ((s1 == "CORRECT") | (s2 == "CORRECT")).sum()
        result["CORRECT"] = numerator / denominator if denominator else float("nan")
        
        other_labels=["INCORRECT", "MALFORMED","EMPTY", "NO_FINAL","NO_FINAL_ANSWER", "QUESTION_GENERATED"]
        numerator   = sum([ct.get(label, pd.Series(dtype=int)).get(label, 0) for label in other_labels])
        denominator = ((s1.isin(other_labels)) | (s2.isin(other_labels))).sum()
        result["OTHER"] = numerator / denominator if denominator else float("nan")

        # --- Agreement metrics ---
        result["cohens_kappa_multi"] = self._cohens_kappa(s1, s2)
        result["krippendorff_alpha_multi"] = self._krippendorff_alpha_nominal(s1, s2)
        
        # binarize series
        mapping={l:"OTHER" for l in other_labels}
        mapping["CORRECT"]="CORRECT";mapping["JUDGE_FAIL"]="JUDGE_FAIL"
        s1_bin=s1.apply(lambda x: mapping[x])
        s2_bin=s2.apply(lambda x: mapping[x])
        
        result["cohens_kappa_bin"] = self._cohens_kappa(s1_bin, s2_bin)
        result["krippendorff_alpha_bin"] = self._krippendorff_alpha_nominal(s1_bin, s2_bin)
        return result

    @staticmethod
    def _cohens_kappa(s1, s2):
        from sklearn.metrics import cohen_kappa_score
        try:
            return float(cohen_kappa_score(s1, s2))
        except ValueError:
            # e.g. single label in one series
            return float("nan")

    @staticmethod
    def _krippendorff_alpha_nominal(s1, s2):
        """
        Krippendorff's alpha for nominal data with 2 coders.
        Computed from the coincidence matrix; alpha = 1 - Do/De.
        """
        import numpy as np

        df = pd.DataFrame({"c1": s1, "c2": s2}).dropna()
        # Only keep rows where both coders assigned a value
        df = df[(df["c1"] != "NAN") & (df["c2"] != "NAN")]
        n = len(df)
        if n < 2:
            return float("nan")

        # Build value counts / coincidence matrix
        categories = sorted(set(df["c1"]).union(set(df["c2"])))
        idx = {c: i for i, c in enumerate(categories)}
        k = len(categories)
        if k < 2:
            return float("nan")

        # Coincidence matrix o_ck for 2 coders (each unit contributes 2 values)
        o = np.zeros((k, k), dtype=float)
        for a, b in zip(df["c1"], df["c2"]):
            i, j = idx[a], idx[b]
            if i == j:
                # n_u - 1 = 1, so o_ii gets 1 per coinciding pair (times m_u-1 = 1)
                o[i, i] += 1.0
            else:
                o[i, j] += 0.5
                o[j, i] += 0.5

        n_total = o.sum()  # = n (number of pairable values = 2*n_units - ... here just n*2/2)
        # Marginal totals
        n_c = o.sum(axis=1)  # per category

        # Observed disagreement (nominal)
        Do = (n_total**2 - np.trace(o) * 2 - (np.trace(o)) )  # placeholder, replaced below
        # Correct nominal Do: Do = (1/n) * sum_{c!=k} o_ck
        Do = (o.sum() - np.trace(o)) / n_total if n_total else float("nan")

        # Expected disagreement (nominal): De = (1/(n*(n-1))) * sum_{c!=k} n_c * n_k
        if n_total <= 1:
            return float("nan")
        De = (n_total**2 - np.sum(n_c**2)) / (n_total * (n_total - 1))

        if De == 0:
            return float("nan")
        return float(1.0 - Do / De)
    
    @staticmethod
    def cmh_test(A,B,C,D):
        N1 = A + B  # Row 1 total (Cases)
        N2 = C + D  # Row 2 total (Controls)
        M1 = A + C  # Column 1 total (Treatment)
        M2 = B + D  # Column 2 total (No treatment)
        T  = A + B + C + D # Total stratum size

        # Avoid division by zero in case any stratum is completely empty
        valid = T > 0
        A, B, C, D = A[valid], B[valid], C[valid], D[valid]
        N1, N2, M1, M2, T = N1[valid], N2[valid], M1[valid], M2[valid], T[valid]

        # 3. Calculate the Common Odds Ratio (R)
        # R = Sum(A_i * D_i / T_i) / Sum(B_i * C_i / T_i)
        R_numerator = (A * D / T).sum()
        R_denominator = (B * C / T).sum()

        if R_denominator == 0:
            common_odds_ratio = np.nan # Undefined if the denominator is zero
        else:
            common_odds_ratio = R_numerator / R_denominator

        # 4. Calculate the CMH Test Statistic
        # Expected value for A_i: E(A_i) = N1_i * M1_i / T_i
        expected_A = (N1 * M1) / T

        # Variance of A_i: Var(A_i) = (N1_i * N2_i * M1_i * M2_i) / (T_i^2 * (T_i - 1))
        variance_A = (N1 * N2 * M1 * M2) / ((T**2) * (T - 1))

        # Sum of differences and sum of variances
        sum_diff = (A - expected_A).sum()
        sum_variance = variance_A.sum()

        # Xi_CMH calculation
        if sum_variance == 0:
            cmh_statistic = np.nan
            p_value = np.nan
        else:
            cmh_statistic = (sum_diff**2) / sum_variance
            
            # 5. Calculate the p-value
            # The CMH statistic follows a Chi-square distribution with 1 degree of freedom
            p_value = chi2.sf(cmh_statistic, df=1)

        # --- Print Results ---
        print(f"Common Odds Ratio (R): {common_odds_ratio:.4f}")
        print(f"CMH Statistic (Xi_CMH): {cmh_statistic:.4f}")
        print(f"P-value: {p_value:.4e}")

        if p_value < 0.05:
            print("Conclusion: Reject the null hypothesis. There is a significant association between treatment and outcome.")
        else:
            print("Conclusion: Fail to reject the null hypothesis. There is no significant association.")
    
    def plot_tradeoffs(self, x, *ys, group_labels = None, names=None, colors=None, titles=None, skip_labels=None, xlabel='base instability', figsize=(20, 4), ncols=4):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.lines import Line2D    
        n_plots = len(ys)
        nrows = 1
        if skip_labels==None:
            skip_labels=[]
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        
        n_groups = len(names)
        
        # Plot each subplot
        for idx, y in enumerate(ys):
            if idx < len(axes):  # Ensure we don't exceed available axes
                ax = axes[idx]
                
                # Plot each group
                for group in range(n_groups):
                    if not group in skip_labels:
                        mask = [g == group for g in group_labels]
                        ax.scatter(np.array(x)[mask], np.array(y)[mask], 
                                color=colors[group % len(colors)], 
                                label=names[group % len(names)])
                
                # Set title and labels
                if idx < len(titles):
                    ax.set_title(titles[idx])
                ax.set_xlabel(xlabel)
                ax.set_ylabel(titles[idx] if titles and idx < len(titles) else f'y{idx+1}')
        
        # Create custom legend handles
        legend_elements = [Line2D([0], [0], marker='o', color='w', 
                                markerfacecolor=colors[i % len(colors)], 
                                label=names[i % len(names)], markersize=10) 
                        for i in range(n_groups)]
        
        # Add a single legend for the entire figure
        fig.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.0, 0.5))
        
        plt.tight_layout()
        plt.show()

    def comprehensive_statistical_test(self, y_data, group_labels, names, y_name):
        # --- originals are never reassigned ---
        y_orig     = np.asarray(y_data, dtype=float)
        labels_orig = np.asarray(group_labels)

        finite = np.isfinite(y_orig)
        n_dropped = int((~finite).sum())
        if n_dropped:
            print(f"\n[y_name={y_name}] Ignoring {n_dropped} non-finite values "
                f"(NaN/Inf) out of {len(y_orig)}")

        # --- local cleaned views, indexed from ORIGINAL positions ---
        idx_clean   = np.where(finite)[0]          # original indices
        y_clean     = y_orig[idx_clean]            # copy, originals untouched
        labels_clean = labels_orig[idx_clean]      # <- correct alignment

        # Group using the cleaned copies
        groups = {i: [] for i in range(len(names))}
        for label, value in zip(labels_clean, y_clean):
            groups[int(label)].append(value)
        group_values = [np.array(groups[i], dtype=float) for i in range(len(names))]

        print(f"\n--- Statistical Analysis for {y_name} ---")
        print(f"Sample sizes (finite only): {[len(g) for g in group_values]}")

        # Skip groups we cannot analyze (n<3 or zero variance)
        analyzable = [i for i, g in enumerate(group_values)
                    if len(g) >= 3 and np.std(g) > 0]
        skipped = [names[i] for i, g in enumerate(group_values) if i not in analyzable]
        if skipped:
            print(f"  Skipping (n<3 or zero variance): {skipped}")

        # Normality test
        print("\nNormality test (Shapiro-Wilk):")
        normal = True
        for i in analyzable:
            _, p = stats.shapiro(group_values[i])
            is_normal = np.isfinite(p) and p > 0.05
            normal &= is_normal
            print(f"  {names[i]}: p={p:.4f} {'(normal)' if is_normal else '(non-normal)'}")

        if len(analyzable) < 2:
            print("Not enough analyzable groups for hypothesis testing.")
            return group_values

        test_vals  = [group_values[i] for i in analyzable]
        test_names = [names[i] for i in analyzable]

        if normal:
            f_stat, p_anova = stats.f_oneway(*test_vals)
            print(f"\nOne-way ANOVA: F={f_stat:.3f}, p={p_anova:.4f}")

            if p_anova < 0.05:
                print("Significant differences found. Post-hoc tests:")
                try:
                    from statsmodels.stats.multicomp import pairwise_tukeyhsd
                    # y_clean and labels_clean are both already aligned & finite
                    print(pairwise_tukeyhsd(y_clean, labels_clean))
                except ImportError:
                    print("statsmodels not available, using pairwise t-tests "
                        "with Bonferroni correction:")
                    n_comparisons = len(test_names) * (len(test_names) - 1) // 2
                    alpha_corrected = 0.05 / n_comparisons
                    for (i, j) in combinations(range(len(test_names)), 2):
                        t_stat, p_val = stats.ttest_ind(test_vals[i], test_vals[j])
                        sig = "***" if p_val < alpha_corrected else ("*" if p_val < 0.05 else "ns")
                        print(f"  {test_names[i]} vs {test_names[j]}: "
                            f"t={t_stat:.3f}, p={p_val:.4f} {sig}")
            else:
                print(f"No significant differences between groups (p={p_anova:.4f})")

        else:
            h_stat, p_kruskal = kruskal(*test_vals)
            print(f"\nKruskal-Wallis H-test: H={h_stat:.3f}, p={p_kruskal:.4f}")

            if p_kruskal < 0.05:
                print("Significant differences found. Post-hoc Mann-Whitney U tests:")
                n_comparisons = len(test_names) * (len(test_names) - 1) // 2
                alpha_corrected = 0.05 / n_comparisons
                for (i, j) in combinations(range(len(test_names)), 2):
                    u_stat, p_mw = mannwhitneyu(test_vals[i], test_vals[j],
                                                alternative='two-sided')
                    sig = "***" if p_mw < alpha_corrected else ("*" if p_mw < 0.05 else "ns")
                    print(f"  {test_names[i]} vs {test_names[j]}: "
                        f"U={u_stat:.0f}, p={p_mw:.4f} {sig}")
                    print(f"    (Bonferroni corrected α = {alpha_corrected:.4f})")
            else:
                print("No significant differences between groups (p ≥ 0.05)")

        return group_values

    def plot_tradeoffs_with_stats(self, x, *ys, group_labels=None, names=None, colors=None, 
                                titles=None, xlabel='base instability', 
                                figsize=(20, 4), ncols=4):
        """
        Plot tradeoffs and perform statistical tests between groups
        """
        nrows = 1
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        
        # Handle case where ncols=1
        if ncols == 1:
            axes = [axes]
        
        n_groups = len(names)
        
        # Store statistics for each y
        all_group_statistics = []
        
        for idx, y in enumerate(ys):
            if idx < len(axes):
                ax = axes[idx]
                
                # Collect data for each group
                group_statistics = []
                for group in range(n_groups):
                    mask = [g == group for g in group_labels]
                    group_data = np.array(y)[mask]
                    group_statistics.append(group_data)
                    
                    # Plot individual group
                    ax.scatter(np.array(x)[mask], group_data, 
                            label=names[group], 
                            color=colors[group] if colors else None,
                            alpha=0.7, s=50)
                
                all_group_statistics.append(group_statistics)
                
                ax.set_title(titles[idx] if titles else f'Y{idx+1}')
                ax.set_xlabel(xlabel)
                # ax.legend(loc='best', fontsize='small')
                ax.grid(True, alpha=0.3)
        
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower right', ncol=n_groups, fontsize='small')
        plt.tight_layout()
        plt.show()
        
        # Perform statistical tests
        print("\n" + "="*80)
        print("STATISTICAL ANALYSIS: Group Comparisons")
        print("="*80)
        
        self.comprehensive_statistical_test(
            y_data=np.array(x),
            group_labels=group_labels,
            names=names,
            y_name="flips"
        )
        
        for idx, (y, y_name) in enumerate(zip(ys, titles)):
            if idx < len(axes):
                # Perform statistical test
                self.comprehensive_statistical_test(
                    y_data=np.array(y),
                    group_labels=group_labels,
                    names=names,
                    y_name=y_name
                )
        
        return fig, axes, all_group_statistics


if __name__ =="__main__":
    import argparse
    import time
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Execute the model optimization pipeline")
    parser.add_argument("--models-path", default="./out/smollm2", help="where ggufs and gptqmodels are")
    parser.add_argument("--results-path", default="./out/smollm2/benchmark_results", help="where results are")
    parser.add_argument("--server-url",default="http://localhost:8080")
    args = parser.parse_args()
    
    folder_path = Path(args.models_path)
    # run all ggufs (original_q16, pruned_q16, pruned_qX) and /quantized/model_{gptq|awq}X.safetensors
    
    # models = [str(path.parent) for path in folder_path.rglob("quantize_config.json")] + [str(path) for path in folder_path.rglob("*.gguf")]
    models=[
            # "./out/smollm2/pruned/unstructured/sparsegpt/0.2/smollm2_unstructured_sparsegpt_0.2_q16.gguf",
            # "./out/olmo2/quantized/olmo2_gptq_4",
            # "./out/olmo2/pruned/unstructured/sparsegpt/0.5/olmo2_unstructured_sparsegpt_0.5_q16.gguf",
            # "./out/smollm2/pruned/unstructured/wanda/0.2/smollm2_unstructured_wanda_0.2_q16.gguf",
            # "./out/olmo2/pruned/unstructured/wanda/0.5/olmo2_unstructured_wanda_0.5_q16.gguf",
            # "./out/olmo2/pruned/unstructured/sparsegpt/0.2/olmo2_unstructured_sparsegpt_0.2_q16.gguf",
            # "./out/olmo2/pruned/unstructured/sparsegpt/0.5/olmo2_unstructured_sparsegpt_0.5_q16.gguf",
            # "./out/olmo2/pruned/unstructured/wanda/0.2/olmo2_unstructured_wanda_0.2_q16.gguf",
            # "./out/olmo2/pruned/unstructured/wanda/0.5/olmo2_unstructured_wanda_0.5_q16.gguf",
            # "./out/olmo2/original/olmo2_q16.gguf",
            # "./out/olmo2/quantized/olmo2_llama.cpp_8/olmo2_Q8_0.gguf",
            "./out/olmo2/quantized/olmo2_gptq_8",
            "./out/olmo2/quantized/olmo2_unstructured_sparsegpt_0.2_gptq_4",
            "./out/olmo2/quantized/olmo2_unstructured_wanda_0.2_gptq_4"
            ]
    logger.info(f"models found: {models}")
    # models also can be hf link for remote server
    
    client=BenchLLMClient(args.server_url)
    for model in models:
        client.start_server(model)
        time.sleep(400) # waiting is performed ob server side
        client.bench_speed()
        # client.bench_perplexity()
        client.save_to_file(f'./{args.results_path}/{client.model_id}')
        client.stop_server()
        time.sleep(120)