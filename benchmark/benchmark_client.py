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
import numpy as np
from scipy.stats import binom, chi2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BenchLLMClient:
    def __init__(self,server_url,wiki_path="./wikitext-2-raw/wiki.test.raw"):
        self.model_id=None
        self.server_type=None
        self.wiki_path=wiki_path
        self.amount_samples=8 # tune parameter if ppl list is empty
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
                "max_tokens": 64,
                "temperature": 10,
                "repetition_penalty":1.1,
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
        n_min, n_max = sorted([b, c])
        pvalue = 2 * binom.cdf(n_min, n_min+n_max, 0.5) - binom.pmf(n_min, n_min+n_max, 0.5)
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
        for i in range(len(json_files)):
            df = dfs[i]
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
            
            # determenistic categories
            d_base_category = pd.Series(determenistic_categories[base_model_idx])
            d_curr_category = raw_metrics_df['d_category']
            d_base_transitions=pd.crosstab(d_curr_category, d_base_category)
            # mcnemar compared to base model
            # treatment_c_curr_c=treatment_transitions.get("CORRECT").get("CORRECT").item()
            # treatment_c_curr_other=(curr_no_prune_category=="CORRECT").sum()-treatment_c_curr_c
            # treatment_wrong_curr_wrong=np.trace(treatment_transitions)-treatment_c_curr_c
            # treatment_wrong_curr_other=n-treatment_c_curr_c-treatment_wrong_curr_wrong-treatment_c_curr_other
            d_base_c_curr_c=d_base_transitions.get("d_correct").get("d_correct").item()
            d_base_c_curr_other=(d_base_category=="d_correct").sum()-d_base_c_curr_c
            common_labels = d_base_transitions.index.intersection(d_base_transitions.columns)
            d_base_trace = sum(d_base_transitions.loc[label, label] for label in common_labels)
            d_base_wrong_curr_wrong=d_base_trace-d_base_c_curr_c
            d_base_wrong_curr_other=n-(d_base_category=="d_correct").sum()-d_base_wrong_curr_wrong

            # semantic categories
            base_category = dfs[base_model_idx]['category']
            curr_category = df['category']
            base_transitions=pd.crosstab(curr_category, base_category, colnames=["category"])
            other_cats_list=["MALFORMED","EMPTY","NO_FINAL_ANSWER","QUESTION_GENERATED"]
            
            base_c_curr_c=base_transitions.get("CORRECT").get("CORRECT").item()
            base_c_curr_ic=base_transitions.get("CORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
            base_c_curr_other=int(base_transitions.get("CORRECT",pd.Series([0])).sum()-base_c_curr_c-base_c_curr_ic-base_transitions.get("CORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item())
            
            common_labels = base_transitions.index.intersection(base_transitions.columns)
            base_trace = sum(base_transitions.loc[label, label] for label in common_labels)
            base_ic_curr_c=base_transitions.get("INCORRECT",pd.Series([0])).get("CORRECT",pd.Series([0])).item()
            base_ic_curr_ic=base_transitions.get("INCORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
            base_ic_curr_other=base_transitions.get("INCORRECT",pd.Series([0])).sum()-base_ic_curr_c-base_ic_curr_ic-base_transitions.get("INCORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item()
            
            base_other_curr_c=int((base_category.isin(other_cats_list) & (curr_category=="CORRECT")).sum())
            base_other_curr_ic=(base_category.isin(other_cats_list) & (curr_category=="INCORRECT")).sum()
            base_other_curr_other=(base_category.isin(other_cats_list)).sum()-base_other_curr_c-base_other_curr_ic-int((base_category.isin(other_cats_list) & (curr_category=="JUDGE_FAIL")).sum())
            base_judge_failed=((base_category=="JUDGE_FAIL") | (curr_category=="JUDGE_FAIL")).sum()
            
            # mcnemar compared to base model
            # base_p_val=self.mcnemar_bowker_pval(base_category,curr_category)
            base_p_val=self.mcnemar_exact_pval(base_c_curr_ic+base_c_curr_other,base_ic_curr_c+base_other_curr_c)
            
            # ci
            benefit_ci=self.bootstrap_categorical((base_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (curr_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})
            harm_ci=self.bootstrap_categorical((curr_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (base_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})
            churn_ci=self.bootstrap_categorical((base_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (curr_category=="CORRECT").to_numpy() ) \
                + (curr_category.isin(["INCORRECT"]+other_cats_list).to_numpy() \
                & (base_category=="CORRECT").to_numpy() )).get(True,{'ci_lower':1,'ci_upper':1,'proportion':1})
            a1=(base_category=="CORRECT").sum()/n
            a2=(curr_category=="CORRECT").sum()/n
            tn1=len(golden_df)
            tn2=len(golden_df)
            base_std_accuracy=(a1*(1-a1)/tn1 + a2*(1-a2)/tn2)**0.5
            
            # mcnemar comparison of current treatment (base->pruning->quant) vs no treatment (base->quant)
            treatment_p_val=1
            treatment_std_precision=None
            treatment_std_recall=None
            treatment_delta_precision=None
            treatment_delta_recall=None
            curr_no_prune_category=None
            pure_quantized_idx=None
            treatment_c_curr_c=(df['category']=="CORRECT").sum()
            treatment_c_curr_other=None
            treatment_ppl_diff=None
            treatment_trace=None
            treatment_c_curr_c=None
            treatment_c_curr_ic=None
            treatment_c_curr_other=None
            treatment_trace=None
            treatment_ic_curr_c=None
            treatment_ic_curr_ic=None
            treatment_ic_curr_other=None
            treatment_other_curr_c=None
            treatment_other_curr_ic=None
            treatment_other_curr_other=None
            treatment_judge_failed=None
            treatment_p_val=None
            treatment_ppl_diff=None
            if "sparsegpt" in json_files[i] or "wanda" in json_files[i]:
                # corresponding no treatment experiment
                pure_quantized=json_files[i].replace("unstructured_","").replace("sparsegpt_","").replace("wanda_","").replace("0.2_","").replace("0.5_","")
                for j in range(len(json_files)):
                    if pure_quantized==json_files[j]:
                        pure_quantized_idx=j
                        break
                if pure_quantized_idx==None:
                    pure_quantized_idx=base_model_idx
                curr_no_prune_category=dfs[pure_quantized_idx]['category']
                treatment_transitions=pd.crosstab(curr_category,curr_no_prune_category, colnames=["category"])
                # mcnemar compared treatment to no treatment
                print("comparing treatment model",json_files[i]," to no treatment (no pruning) model",json_files[pure_quantized_idx])
                treatment_c_curr_c=treatment_transitions.get("CORRECT").get("CORRECT").item()
                treatment_c_curr_ic=treatment_transitions.get("CORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
                treatment_c_curr_other=treatment_transitions.get("CORRECT",pd.Series([0])).sum()-treatment_c_curr_c-treatment_c_curr_ic-treatment_transitions.get("CORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item()
                
                common_labels = treatment_transitions.index.intersection(treatment_transitions.columns)
                treatment_trace = sum(treatment_transitions.loc[label, label] for label in common_labels)
                treatment_ic_curr_c=treatment_transitions.get("INCORRECT",pd.Series([0])).get("CORRECT",pd.Series([0])).item()
                treatment_ic_curr_ic=treatment_transitions.get("INCORRECT",pd.Series([0])).get("INCORRECT",pd.Series([0])).item()
                treatment_ic_curr_other=treatment_transitions.get("INCORRECT",pd.Series([0])).sum()-treatment_ic_curr_c-treatment_ic_curr_ic-treatment_transitions.get("INCORRECT",pd.Series([0])).get("JUDGE_FAIL",pd.Series([0])).item()
                
                treatment_other_curr_c=(curr_no_prune_category.isin(other_cats_list) & (curr_category=="CORRECT")).sum()
                treatment_other_curr_ic=(curr_no_prune_category.isin(other_cats_list) & (curr_category=="INCORRECT")).sum()
                treatment_other_curr_other=(curr_no_prune_category.isin(other_cats_list)).sum()-treatment_other_curr_c-treatment_other_curr_ic-int((curr_no_prune_category.isin(other_cats_list) & (curr_category=="JUDGE_FAIL")).sum())
                treatment_judge_failed=((curr_no_prune_category=="JUDGE_FAIL") | (curr_category=="JUDGE_FAIL")).sum()
                
                # treatment_p_val=self.mcnemar_bowker_pval(curr_no_prune_category,curr_category)
                treatment_p_val=self.mcnemar_exact_pval(int(treatment_c_curr_ic+treatment_c_curr_other),int(treatment_ic_curr_c+treatment_other_curr_c))
                treatment_ppl_diff=ppls[i]-ppls[pure_quantized_idx]
                
                # precision ci compared to no treatment model
                tp1=sum(precisions[pure_quantized_idx])/n
                tp2=sum(precisions[i])/n
                tn1=len(golden_df) # precision was calculated for every response
                tn2=len(golden_df) # precision was calculated for every response
                treatment_std_precision=(tp1*(1-tp1)/tn1 + tp2*(1-tp2)/tn2)**0.5
                
                # recall ci compared to no treatment model
                tr1=sum(recalls[pure_quantized_idx])/n
                tr2=sum(recalls[i])/n
                tn1=len(golden_df) # recall was calculated for every response
                tn2=len(golden_df) # recall was calculated for every response
                treatment_std_recall=(tr1*(1-tr1)/tn1 + tr2*(1-tr2)/tn2)**0.5
                
                treatment_delta_precision=sum(precisions[i])/n-sum(precisions[pure_quantized_idx])/n
                treatment_delta_recall=sum(recalls[i])/n-sum(recalls[pure_quantized_idx])/n
            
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
            
            # p1=(base_category=="CORRECT").sum()/len(golden_df["golden_answer"])
            # p2=(curr_category=="CORRECT").sum()/len(golden_df["golden_answer"])
            # n1=(base_category=="CORRECT").sum()+ (base_category=="INCORRECT").sum()
            # n2=(curr_category=="CORRECT").sum()+ (curr_category=="INCORRECT").sum()
            
            # precision ci compared to base model
            base_a1=(base_category=="CORRECT").sum()/n
            base_a2=(curr_category=="CORRECT").sum()/n
            base_n1=len(golden_df) # precision was calculated for every response
            base_n2=len(golden_df) # precision was calculated for every response
            base_std_accuracy=(base_a1*(1-base_a1)/base_n1 + base_a2*(1-base_a2)/base_n2)**0.5
            
            # precision ci compared to base model
            base_p1=sum(precisions[base_model_idx])/n
            base_p2=sum(precisions[i])/n
            base_n1=len(golden_df) # precision was calculated for every response
            base_n2=len(golden_df) # precision was calculated for every response
            base_std_precision=(base_p1*(1-base_p1)/base_n1 + base_p2*(1-base_p2)/base_n2)**0.5
            
            # recall ci compared to base model
            base_r1=sum(recalls[base_model_idx])/n
            base_r2=sum(recalls[i])/n
            base_n1=len(golden_df) # precision was calculated for every response
            base_n2=len(golden_df) # precision was calculated for every response
            base_std_recall=(base_r1*(1-base_r1)/base_n1 + base_r2*(1-base_r2)/base_n2)**0.5
            
            aggregated_metrics_analysis_df.append({
                "name":name,
                
                "base ppl delta":ppls[i]-ppls[base_model_idx],
                "d base cor->cor": d_base_c_curr_c, #base to optimized
                "d base cor->other":d_base_c_curr_other,#base to optimized
                "d base wrong->other":d_base_wrong_curr_other,
                "d base wrong->wrong":d_base_wrong_curr_wrong,
                
                "s base cor->cor": base_c_curr_c, #base to optimized
                "s base cor->incor":base_c_curr_ic,     # harm flips
                "s base cor->other":base_c_curr_other,  # harm flips
                "s base incor->cor":base_ic_curr_c,  # benefit flips
                "s base incor->incor":base_ic_curr_ic,
                "s base incor->other":base_ic_curr_other,
                "s base other->cor":base_other_curr_c,#benefit flips
                "s base other->incor":base_other_curr_ic,
                "s base other->other":base_other_curr_other,
                "s base judge_failed":base_judge_failed,
                "s benefit flips":base_ic_curr_c+base_other_curr_c, 
                "s harm flips" :base_c_curr_ic+base_c_curr_other,
                "s base flips":base_c_curr_ic+base_c_curr_other+base_ic_curr_c+base_other_curr_c,
                "s base instability":n-base_trace,
                "s base delta s_accuracy": (curr_category=="CORRECT").sum()/n - (base_category=="CORRECT").sum()/n,
                "s base delta d_accuracy":determenistic_categories[i].count("d_correct")/n - determenistic_categories[base_model_idx].count("d_correct")/n,
                "s base delta precision":base_p2-base_p1,
                "s base delta recall":base_r2-base_r1,
                "s base ci accuracy":f"{base_a2 - 1.96 * base_std_accuracy:.2f}..{
                                   base_a2 + 1.96 * base_std_accuracy:.2f}",
                "s base ci precision": f"{base_p2 - 1.96 * base_std_precision:.2f}..{
                                   base_p2 + 1.96 * base_std_precision:.2f}",
                "s base ci recall":f"{base_r2 - 1.96 * base_std_recall:.2f}..{
                                   base_r2 + 1.96 * base_std_recall:.2f}",
                "s base ci benefit":f"{benefit_ci['proportion']}∈ {benefit_ci['ci_lower']}..{benefit_ci['ci_upper']}" if benefit_ci['ci_lower']<=benefit_ci['proportion']<=benefit_ci['ci_upper'] \
                    else f"{benefit_ci['proportion']}∉ {benefit_ci['ci_lower']}..{benefit_ci['ci_upper']}",
                "s base ci harm":f"{harm_ci['proportion']}∈ {harm_ci['ci_lower']}..{harm_ci['ci_upper']}" if harm_ci['ci_lower']<=harm_ci['proportion']<=harm_ci['ci_upper'] \
                    else f"{harm_ci['proportion']}∉ {harm_ci['ci_lower']}..{harm_ci['ci_upper']}",
                "s base ci churn":f"{churn_ci['proportion']}∈ {churn_ci['ci_lower']}..{churn_ci['ci_upper']}" if churn_ci['ci_lower']<=churn_ci['proportion']<=churn_ci['ci_upper'] \
                    else f"{churn_ci['proportion']}∉ {churn_ci['ci_lower']}..{churn_ci['ci_upper']}",
                "s base mcnemar p": str(f"{base_p_val:.2f}") if base_p_val<0.1 else ">", # represents that base and optimized distributions differ
                
                "s treat ppl delta": treatment_ppl_diff if treatment_ppl_diff != None else 0,
                "s treat cor->cor": treatment_c_curr_c if treatment_c_curr_c != None else 0,
                "s treat cor->incor": treatment_c_curr_ic if treatment_c_curr_ic != None else 0,     # harm flips
                "s treat cor->other": treatment_c_curr_other if treatment_c_curr_other != None else 0,  # harm flips
                "s treat incor->cor": treatment_ic_curr_c if treatment_ic_curr_c != None else 0,  # benefit flips
                "s treat incor->incor": treatment_ic_curr_ic if treatment_ic_curr_ic != None else 0,
                "s treat incor->other": treatment_ic_curr_other if treatment_ic_curr_other != None else 0,
                "s treat other->cor": treatment_other_curr_c if treatment_other_curr_c != None else 0,  # benefit flips
                "s treat other->incor": treatment_other_curr_ic if treatment_other_curr_ic != None else 0,
                "s treat other->other": treatment_other_curr_other if treatment_other_curr_other != None else 0,
                "s treat judge_failed":treatment_judge_failed if treatment_judge_failed != None else 0,
                "s treatment flips": (treatment_c_curr_ic + treatment_c_curr_other + treatment_ic_curr_c + treatment_other_curr_c) if all(x != None for x in [treatment_c_curr_ic, treatment_c_curr_other, treatment_ic_curr_c, treatment_other_curr_c]) else 0,
                "s treatment instability": (treatment_c_curr_ic + treatment_c_curr_other + treatment_ic_curr_c + treatment_ic_curr_other + treatment_other_curr_c + treatment_other_curr_ic) if all(x != None for x in [treatment_c_curr_ic, treatment_c_curr_other, treatment_ic_curr_c, treatment_other_curr_c]) else 0,
                "s treatment delta s_accuracy":(curr_category=="CORRECT").sum()/n - (curr_no_prune_category=="CORRECT").sum()/n if curr_no_prune_category is not None else 0,
                "s treatment delta d_accuracy":determenistic_categories[i].count("d_correct")/n - determenistic_categories[pure_quantized_idx].count("d_correct")/n if pure_quantized_idx else 0,
                "s treatment delta precision":treatment_delta_precision if treatment_delta_precision else 0,
                "s treatment delta recall":treatment_delta_recall if treatment_delta_recall else 0,
                "s treatment ci precision": f"{base_p2 - 1.96 * treatment_std_precision:.2f}..{
                                   base_p2 + 1.96 * treatment_std_precision:.2f}" if treatment_std_precision else 0,
                "s treatment ci recall": f"{base_r2 - 1.96 * treatment_std_recall:.2f}..{
                                   base_r2 + 1.96 * treatment_std_recall:.2f}" if treatment_std_recall else 0,
                "s treatment mcnemar p": str(f"{treatment_p_val:.2f}") if treatment_p_val and treatment_p_val<0.1 else ">" # represents that pruned and pruned->quantized distributions differ
            })

        aggregated_metrics_df = pd.DataFrame(aggregated_metrics_df).sort_values(by="name",key=lambda x: x.str[::-1]).reset_index(drop=True)
        analysis_df=pd.DataFrame(aggregated_metrics_analysis_df).sort_values(by="name",key=lambda x: x.str[::-1]).reset_index(drop=True)
        return aggregated_metrics_df, analysis_df
    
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
        
        other_labels=["INCORRECT", "MALFORMED","EMPTY", "NO_FINAL_ANSWER", "QUESTION_GENERATED"]
        numerator   = sum([ct.get(label, pd.Series(dtype=int)).get(label, 0) for label in other_labels])
        denominator = ((s1.isin(other_labels)) | (s2.isin(other_labels))).sum()
        result["OTHER"] = numerator / denominator if denominator else float("nan")
        
        return result
    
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
    models=["./out/smollm2/pruned/unstructured/sparsegpt/0.2/smollm2_unstructured_sparsegpt_0.2_q16.gguf",
            "./out/olmo2/quantized/olmo2_gptq_4",
            # "./out/smollm2/pruned/unstructured/sparsegpt/0.5/smollm2_unstructured_sparsegpt_0.5_q16.gguf",
            # "./out/smollm2/pruned/unstructured/wanda/0.2/smollm2_unstructured_wanda_0.2_q16.gguf",
            # "./out/smollm2/pruned/unstructured/wanda/0.5/smollm2_unstructured_wanda_0.5_q16.gguf",
            # "./out/olmo2/pruned/unstructured/sparsegpt/0.2/olmo2_unstructured_sparsegpt_0.2_q16.gguf",
            # "./out/olmo2/pruned/unstructured/sparsegpt/0.5/olmo2_unstructured_sparsegpt_0.5_q16.gguf",
            # "./out/olmo2/pruned/unstructured/wanda/0.2/olmo2_unstructured_wanda_0.2_q16.gguf",
            # "./out/olmo2/pruned/unstructured/wanda/0.5/olmo2_unstructured_wanda_0.5_q16.gguf",
            ]
    logger.info(f"models found: {models}")
    # models also can be hf link for remote server
    
    client=BenchLLMClient(args.server_url)
    for model in models:
        client.start_server(model)
        time.sleep(400) # waiting is performed ob server side
        client.bench_speed()
        client.bench_perplexity()
        client.save_to_file(f'./{args.results_path}/{client.model_id}')
        client.stop_server()
        time.sleep(120)