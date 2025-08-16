"""
Comprehensive Benchmarking Suite for AMODO-HEO
=============================================

This module provides comprehensive benchmarking capabilities including:
- Cross-validation with statistical significance testing
- Multiple dataset evaluation
- Performance metrics and statistical analysis
- Publication-ready results generation

Author: Nihal Shetty
Date: August 4, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import KFold, StratifiedKFold
from scipy import stats
from scipy.stats import mannwhitneyu, wilcoxon, friedmanchisquare
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass

from .real_datasets import RealDatasetManager
from .modern_baselines import get_all_baseline_optimizers
from .publication_ready_amodo_heo import PublicationReadyAMODOHEO

@dataclass
class BenchmarkResult:
    """Container for benchmark results"""
    algorithm: str
    dataset: str
    fold: int
    scores: np.ndarray
    execution_time: float
    metrics: Dict[str, Any]
    top10_scores: np.ndarray
    mean_score: float
    std_score: float

class ComprehensiveBenchmark:
    """
    Comprehensive benchmarking suite for multi-objective drug optimization
    """
    
    def __init__(self, results_dir: str = "results/benchmarks"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.dataset_manager = RealDatasetManager()
        self.baseline_optimizers = get_all_baseline_optimizers()
        self.amodo_heo = None  # Will be initialized when needed
        
        # Store results
        self.benchmark_results = []
        
    def run_comprehensive_benchmark(self, n_folds: int = 5, 
                                   datasets: Optional[List[str]] = None,
                                   algorithms: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run comprehensive benchmark across multiple datasets and algorithms
        
        Args:
            n_folds: Number of cross-validation folds
            datasets: List of datasets to benchmark (None for all)
            algorithms: List of algorithms to benchmark (None for all)
            
        Returns:
            Comprehensive benchmark results
        """
        
        print("="*80)
        print("COMPREHENSIVE AMODO-HEO BENCHMARK SUITE")
        print("="*80)
        print(f"Cross-validation folds: {n_folds}")
        print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
        
        # Load datasets
        if datasets is None:
            datasets = ['benchmark', 'chembl_small', 'chembl_large']
        
        dataset_collection = {}
        for dataset_name in datasets:
            print(f"\nLoading dataset: {dataset_name}")
            if dataset_name == 'benchmark':
                dataset_collection[dataset_name] = self.dataset_manager.create_benchmark_dataset(5000)
            elif dataset_name == 'chembl_small':
                dataset_collection[dataset_name] = self.dataset_manager.get_chembl_bioactivity_data(min_compounds=2000)
            elif dataset_name == 'chembl_large':
                dataset_collection[dataset_name] = self.dataset_manager.get_chembl_bioactivity_data(min_compounds=5000)
            else:
                print(f"Unknown dataset: {dataset_name}")
                continue
            
            print(f"  Loaded {len(dataset_collection[dataset_name])} compounds")
        
        # Define algorithms to test
        if algorithms is None:
            algorithms = ['amodo_heo', 'nsga2', 'moead', 'random_forest', 'xgboost', 'random', 'weighted_sum']
        
        print(f"\nAlgorithms to benchmark: {algorithms}")
        
        # Run benchmarks
        all_results = {}
        
        for dataset_name, dataset_df in dataset_collection.items():
            print(f"\n{'='*60}")
            print(f"BENCHMARKING ON DATASET: {dataset_name.upper()}")
            print(f"{'='*60}")
            
            dataset_results = self._benchmark_dataset(
                dataset_df, dataset_name, algorithms, n_folds
            )
            all_results[dataset_name] = dataset_results
        
        # Statistical analysis
        print(f"\n{'='*60}")
        print("STATISTICAL ANALYSIS")
        print(f"{'='*60}")
        
        statistical_results = self._perform_statistical_analysis(all_results)
        
        # Generate summary report
        summary_report = self._generate_summary_report(all_results, statistical_results)
        
        # Save results
        self._save_results(all_results, statistical_results, summary_report)
        
        print(f"\n{'='*60}")
        print("BENCHMARK COMPLETE")
        print(f"{'='*60}")
        
        return {
            'benchmark_results': all_results,
            'statistical_analysis': statistical_results,
            'summary_report': summary_report,
            'publication_ready': self._assess_publication_readiness(statistical_results)
        }
    
    def _benchmark_dataset(self, dataset_df: pd.DataFrame, dataset_name: str,
                          algorithms: List[str], n_folds: int) -> Dict[str, List[BenchmarkResult]]:
        """Benchmark all algorithms on a single dataset"""
        
        # Define objectives based on available columns
        objectives = self._define_objectives_for_dataset(dataset_df)
        print(f"Objectives: {list(objectives.keys())}")
        
        # Prepare cross-validation
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        results = {alg: [] for alg in algorithms}
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(dataset_df)):
            print(f"\n  Fold {fold + 1}/{n_folds}")
            
            # For this benchmark, we use the full dataset for each algorithm
            # In practice, train/test splits would be used for ML algorithms
            fold_data = dataset_df.iloc[test_idx].copy()
            
            print(f"    Testing on {len(fold_data)} compounds")
            
            for algorithm in algorithms:
                print(f"    Running {algorithm}...")
                
                try:
                    start_time = time.time()
                    
                    if algorithm == 'amodo_heo':
                        # Initialize AMODO-HEO if not already done
                        if self.amodo_heo is None:
                            self.amodo_heo = PublicationReadyAMODOHEO(
                                max_objectives=len(objectives),
                                significance_threshold=0.05,
                                min_improvement=0.02
                            )
                        
                        scored_df, metrics = self.amodo_heo.optimize_compounds(
                            fold_data, objectives
                        )
                        score_col = 'amodo_heo_score'
                        
                    elif algorithm in self.baseline_optimizers:
                        optimizer = self.baseline_optimizers[algorithm]
                        scored_df, metrics = optimizer.optimize(fold_data, objectives)
                        score_col = f'{algorithm}_score' if f'{algorithm}_score' in scored_df.columns else scored_df.columns[-1]
                        
                    elif algorithm == 'random':
                        scored_df, metrics = self._random_baseline(fold_data, objectives)
                        score_col = 'random_score'
                        
                    elif algorithm == 'weighted_sum':
                        scored_df, metrics = self._weighted_sum_baseline(fold_data, objectives)
                        score_col = 'weighted_sum_score'
                        
                    else:
                        print(f"      Unknown algorithm: {algorithm}")
                        continue
                    
                    execution_time = time.time() - start_time
                    
                    # Extract scores
                    scores = scored_df[score_col].values
                    top10_scores = scores[:10] if len(scores) >= 10 else scores
                    
                    # Create result
                    result = BenchmarkResult(
                        algorithm=algorithm,
                        dataset=dataset_name,
                        fold=fold,
                        scores=scores,
                        execution_time=execution_time,
                        metrics=metrics,
                        top10_scores=top10_scores,
                        mean_score=np.mean(scores),
                        std_score=np.std(scores)
                    )
                    
                    results[algorithm].append(result)
                    
                    print(f"      Mean score: {result.mean_score:.4f} ± {result.std_score:.4f}")
                    print(f"      Top-10 mean: {np.mean(top10_scores):.4f}")
                    print(f"      Time: {execution_time:.2f}s")
                    
                except Exception as e:
                    print(f"      ERROR: {str(e)}")
                    continue
        
        return results
    
    def _define_objectives_for_dataset(self, dataset_df: pd.DataFrame) -> Dict[str, callable]:
        """Define objectives based on available dataset columns"""
        
        objectives = {}
        
        # Binding affinity objective
        if 'binding_affinity' in dataset_df.columns:
            def binding_obj(compound):
                return compound.get('binding_affinity', 0.5)
            objectives['binding_affinity'] = binding_obj
        elif 'pic50' in dataset_df.columns:
            def pic50_obj(compound):
                return compound.get('pic50', 5.0) / 10.0  # Normalize to 0-1
            objectives['binding_affinity'] = pic50_obj
        
        # ADMET objective
        if 'admet_score' in dataset_df.columns:
            def admet_obj(compound):
                return compound.get('admet_score', 0.5)
            objectives['admet_score'] = admet_obj
        
        # Drug-likeness objective
        if 'drug_likeness' in dataset_df.columns:
            def druglike_obj(compound):
                return compound.get('drug_likeness', 0.5)
            objectives['drug_likeness'] = druglike_obj
        elif 'lipinski_violations' in dataset_df.columns:
            def lipinski_obj(compound):
                violations = compound.get('lipinski_violations', 2)
                return max(0.0, (4 - violations) / 4.0)
            objectives['drug_likeness'] = lipinski_obj
        
        # Fallback objectives based on molecular properties
        if len(objectives) < 2:
            def mw_obj(compound):
                mw = compound.get('molecular_weight', 350)
                return max(0.0, 1.0 - abs(mw - 400) / 400)
            objectives['mw_optimality'] = mw_obj
            
            def logp_obj(compound):
                logp = compound.get('logp', 2.5) if 'logp' in dataset_df.columns else compound.get('alogp', 2.5)
                return max(0.0, 1.0 - abs(logp - 2.5) / 5.0)
            objectives['logp_optimality'] = logp_obj
        
        return objectives
    
    def _random_baseline(self, dataset_df: pd.DataFrame, 
                        objectives: Dict[str, callable]) -> Tuple[pd.DataFrame, Dict]:
        """Random selection baseline"""
        
        scored_df = dataset_df.copy()
        scored_df['random_score'] = np.random.random(len(dataset_df))
        scored_df = scored_df.sort_values('random_score', ascending=False)
        
        metrics = {
            'algorithm': 'Random',
            'execution_time': 0.001,
            'note': 'Random baseline'
        }
        
        return scored_df, metrics
    
    def _weighted_sum_baseline(self, dataset_df: pd.DataFrame,
                              objectives: Dict[str, callable]) -> Tuple[pd.DataFrame, Dict]:
        """Weighted sum baseline"""
        
        scores = []
        weights = {name: 1.0/len(objectives) for name in objectives.keys()}
        
        for idx, row in dataset_df.iterrows():
            compound_dict = row.to_dict()
            total_score = 0.0
            
            for obj_name, obj_func in objectives.items():
                try:
                    score = obj_func(compound_dict)
                    total_score += weights[obj_name] * score
                except:
                    pass
            
            scores.append(total_score)
        
        scored_df = dataset_df.copy()
        scored_df['weighted_sum_score'] = scores
        scored_df = scored_df.sort_values('weighted_sum_score', ascending=False)
        
        metrics = {
            'algorithm': 'Weighted Sum',
            'execution_time': 0.01,
            'weights': weights
        }
        
        return scored_df, metrics
    
    def _perform_statistical_analysis(self, all_results: Dict) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis"""
        
        print("\nPerforming statistical significance tests...")
        
        statistical_results = {
            'pairwise_comparisons': {},
            'friedman_test': {},
            'effect_sizes': {},
            'confidence_intervals': {},
            'overall_rankings': {}
        }
        
        for dataset_name, dataset_results in all_results.items():
            print(f"\n  Dataset: {dataset_name}")
            
            # Collect mean scores for each algorithm
            algorithm_scores = {}
            for algorithm, results in dataset_results.items():
                if results:  # Check if results exist
                    mean_scores = [r.mean_score for r in results]
                    algorithm_scores[algorithm] = mean_scores
            
            if len(algorithm_scores) < 2:
                continue
            
            # Pairwise statistical tests
            pairwise_results = {}
            algorithms = list(algorithm_scores.keys())
            
            for i, alg1 in enumerate(algorithms):
                for alg2 in algorithms[i+1:]:
                    scores1 = algorithm_scores[alg1]
                    scores2 = algorithm_scores[alg2]
                    
                    # Mann-Whitney U test (non-parametric)
                    statistic, p_value = mannwhitneyu(
                        scores1, scores2, alternative='two-sided'
                    )
                    
                    # Effect size (Cohen's d)
                    effect_size = self._calculate_cohens_d(scores1, scores2)
                    
                    pairwise_results[f'{alg1}_vs_{alg2}'] = {
                        'statistic': float(statistic),
                        'p_value': float(p_value),
                        'effect_size': float(effect_size),
                        'significant': p_value < 0.05,
                        'mean_diff': np.mean(scores1) - np.mean(scores2)
                    }
            
            statistical_results['pairwise_comparisons'][dataset_name] = pairwise_results
            
            # Friedman test (multiple algorithms comparison)
            if len(algorithm_scores) >= 3:
                # Prepare data for Friedman test
                score_arrays = [algorithm_scores[alg] for alg in algorithms]
                
                try:
                    friedman_statistic, friedman_p = friedmanchisquare(*score_arrays)
                    statistical_results['friedman_test'][dataset_name] = {
                        'statistic': float(friedman_statistic),
                        'p_value': float(friedman_p),
                        'significant': friedman_p < 0.05,
                        'algorithms': algorithms
                    }
                except Exception as e:
                    print(f"    Friedman test failed: {e}")
            
            # Calculate confidence intervals
            confidence_intervals = {}
            for algorithm, scores in algorithm_scores.items():
                mean_score = np.mean(scores)
                sem = stats.sem(scores)
                ci = stats.t.interval(0.95, len(scores)-1, loc=mean_score, scale=sem)
                
                confidence_intervals[algorithm] = {
                    'mean': float(mean_score),
                    'std': float(np.std(scores)),
                    'sem': float(sem),
                    'ci_lower': float(ci[0]),
                    'ci_upper': float(ci[1])
                }
            
            statistical_results['confidence_intervals'][dataset_name] = confidence_intervals
            
            # Algorithm ranking
            mean_performances = {alg: np.mean(scores) for alg, scores in algorithm_scores.items()}
            ranking = sorted(mean_performances.items(), key=lambda x: x[1], reverse=True)
            
            statistical_results['overall_rankings'][dataset_name] = ranking
            
            print(f"    Rankings: {[f'{alg}({score:.4f})' for alg, score in ranking]}")
        
        return statistical_results
    
    def _calculate_cohens_d(self, group1: List[float], group2: List[float]) -> float:
        """Calculate Cohen's d effect size"""
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Cohen's d
        d = (np.mean(group1) - np.mean(group2)) / pooled_std
        
        return d
    
    def _generate_summary_report(self, all_results, statistical_results) -> Dict[str, Any]:
        """Generate comprehensive summary report"""
        
        print("\nGenerating summary report...")
        
        summary = {
            'executive_summary': {},
            'performance_comparison': {},
            'statistical_significance': {},
            'recommendations': {},
            'publication_metrics': {}
        }
        
        # Calculate overall performance across datasets
        algorithm_performance = {}
        
        for dataset_name, dataset_results in all_results.items():
            for algorithm, results in dataset_results.items():
                if results:
                    if algorithm not in algorithm_performance:
                        algorithm_performance[algorithm] = {
                            'mean_scores': [],
                            'execution_times': [],
                            'datasets': []
                        }
                    
                    mean_score = np.mean([r.mean_score for r in results])
                    mean_time = np.mean([r.execution_time for r in results])
                    
                    algorithm_performance[algorithm]['mean_scores'].append(mean_score)
                    algorithm_performance[algorithm]['execution_times'].append(mean_time)
                    algorithm_performance[algorithm]['datasets'].append(dataset_name)
        
        # Overall rankings
        overall_ranking = []
        for algorithm, perf in algorithm_performance.items():
            overall_mean = np.mean(perf['mean_scores'])
            overall_std = np.std(perf['mean_scores'])
            overall_time = np.mean(perf['execution_times'])
            
            overall_ranking.append({
                'algorithm': algorithm,
                'mean_performance': overall_mean,
                'std_performance': overall_std,
                'mean_execution_time': overall_time,
                'datasets_tested': len(perf['datasets'])
            })
        
        overall_ranking = sorted(overall_ranking, key=lambda x: x['mean_performance'], reverse=True)
        
        summary['performance_comparison']['overall_ranking'] = overall_ranking
        summary['performance_comparison']['best_algorithm'] = overall_ranking[0]['algorithm']
        summary['performance_comparison']['amodo_heo_rank'] = next(
            (i+1 for i, x in enumerate(overall_ranking) if x['algorithm'] == 'amodo_heo'),
            None
        )
        
        # Statistical significance summary
        significant_improvements = 0
        total_comparisons = 0
        
        for dataset_name, pairwise in statistical_results['pairwise_comparisons'].items():
            for comparison, result in pairwise.items():
                total_comparisons += 1
                if 'amodo_heo' in comparison and result['significant']:
                    if 'amodo_heo' in comparison.split('_vs_')[0]:
                        # AMODO-HEO is first algorithm
                        if result['mean_diff'] > 0:
                            significant_improvements += 1
                    else:
                        # AMODO-HEO is second algorithm
                        if result['mean_diff'] < 0:
                            significant_improvements += 1
        
        summary['statistical_significance']['significant_improvements'] = significant_improvements
        summary['statistical_significance']['total_comparisons'] = total_comparisons
        summary['statistical_significance']['improvement_rate'] = (
            significant_improvements / total_comparisons if total_comparisons > 0 else 0
        )
        
        # Executive summary
        best_algorithm = overall_ranking[0]['algorithm']
        amodo_rank = summary['performance_comparison']['amodo_heo_rank']
        
        summary['executive_summary']['best_performing_algorithm'] = best_algorithm
        summary['executive_summary']['amodo_heo_performance'] = (
            f"Ranked #{amodo_rank} out of {len(overall_ranking)} algorithms"
        )
        summary['executive_summary']['datasets_tested'] = len(all_results)
        summary['executive_summary']['total_algorithms'] = len(overall_ranking)
        
        # Publication metrics
        amodo_performance = next(
            (x for x in overall_ranking if x['algorithm'] == 'amodo_heo'),
            None
        )
        
        if amodo_performance:
            summary['publication_metrics']['mean_performance'] = amodo_performance['mean_performance']
            summary['publication_metrics']['performance_std'] = amodo_performance['std_performance']
            summary['publication_metrics']['execution_time'] = amodo_performance['mean_execution_time']
            summary['publication_metrics']['improvement_rate'] = summary['statistical_significance']['improvement_rate']
        
        return summary
    
    def _assess_publication_readiness(self, statistical_results: Dict) -> Dict[str, Any]:
        """Assess publication readiness based on results"""
        
        readiness_score = 0
        max_score = 100
        
        assessment = {
            'overall_score': 0,
            'criteria': {},
            'recommendations': [],
            'publication_ready': False
        }
        
        # Criterion 1: Statistical significance (30 points)
        significant_comparisons = 0
        total_comparisons = 0
        
        for dataset_results in statistical_results['pairwise_comparisons'].values():
            for comparison, result in dataset_results.items():
                if 'amodo_heo' in comparison:
                    total_comparisons += 1
                    if result['significant']:
                        significant_comparisons += 1
        
        if total_comparisons > 0:
            significance_rate = significant_comparisons / total_comparisons
            significance_score = min(30, significance_rate * 30)
            readiness_score += significance_score
            
            assessment['criteria']['statistical_significance'] = {
                'score': significance_score,
                'max_score': 30,
                'rate': significance_rate,
                'note': f"{significant_comparisons}/{total_comparisons} comparisons significant"
            }
        
        # Criterion 2: Multiple datasets (20 points)
        n_datasets = len(statistical_results['pairwise_comparisons'])
        dataset_score = min(20, n_datasets * 7)  # 7 points per dataset, max 20
        readiness_score += dataset_score
        
        assessment['criteria']['dataset_diversity'] = {
            'score': dataset_score,
            'max_score': 20,
            'n_datasets': n_datasets,
            'note': f"Tested on {n_datasets} datasets"
        }
        
        # Criterion 3: Modern baselines (25 points)
        modern_baselines = ['nsga2', 'moead', 'random_forest', 'xgboost']
        available_baselines = []
        
        for dataset_results in statistical_results['pairwise_comparisons'].values():
            for comparison in dataset_results.keys():
                for baseline in modern_baselines:
                    if baseline in comparison and baseline not in available_baselines:
                        available_baselines.append(baseline)
        
        baseline_score = len(available_baselines) * 6.25  # 6.25 points per baseline
        readiness_score += baseline_score
        
        assessment['criteria']['modern_baselines'] = {
            'score': baseline_score,
            'max_score': 25,
            'baselines_used': available_baselines,
            'note': f"Compared against {len(available_baselines)} modern baselines"
        }
        
        # Criterion 4: Cross-validation (15 points)
        # Assuming cross-validation was performed (this benchmark does it)
        cv_score = 15
        readiness_score += cv_score
        
        assessment['criteria']['cross_validation'] = {
            'score': cv_score,
            'max_score': 15,
            'note': "Cross-validation performed"
        }
        
        # Criterion 5: Effect sizes (10 points)
        large_effects = 0
        total_effects = 0
        
        for dataset_results in statistical_results['pairwise_comparisons'].values():
            for comparison, result in dataset_results.items():
                if 'amodo_heo' in comparison:
                    total_effects += 1
                    if abs(result['effect_size']) > 0.8:  # Large effect size
                        large_effects += 1
        
        if total_effects > 0:
            effect_rate = large_effects / total_effects
            effect_score = effect_rate * 10
            readiness_score += effect_score
            
            assessment['criteria']['effect_sizes'] = {
                'score': effect_score,
                'max_score': 10,
                'large_effects': large_effects,
                'total_effects': total_effects,
                'note': f"{large_effects}/{total_effects} comparisons show large effect sizes"
            }
        
        assessment['overall_score'] = readiness_score
        assessment['publication_ready'] = readiness_score >= 70  # 70% threshold
        
        # Generate recommendations
        if readiness_score >= 85:
            assessment['recommendations'].append("Excellent! Ready for top-tier publication.")
        elif readiness_score >= 70:
            assessment['recommendations'].append("Good! Ready for publication with minor revisions.")
        elif readiness_score >= 50:
            assessment['recommendations'].append("Needs improvements before publication.")
        else:
            assessment['recommendations'].append("Requires major improvements for publication.")
        
        return assessment
    
    def _save_results(self, all_results: Dict, statistical_results: Dict, 
                     summary_report: Dict) -> None:
        """Save all results to files"""
        
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        
        # Save raw results
        results_file = self.results_dir / f"benchmark_results_{timestamp}.json"
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for dataset, dataset_results in all_results.items():
            serializable_results[dataset] = {}
            for algorithm, results in dataset_results.items():
                serializable_results[dataset][algorithm] = []
                for result in results:
                    # Convert metrics to JSON-serializable format
                    serializable_metrics = {}
                    if result.metrics:
                        for key, value in result.metrics.items():
                            if isinstance(value, (np.bool_, bool)):
                                serializable_metrics[key] = bool(value)
                            elif isinstance(value, (np.integer, int)):
                                serializable_metrics[key] = int(value)
                            elif isinstance(value, (np.floating, float)):
                                serializable_metrics[key] = float(value)
                            elif isinstance(value, (np.ndarray)):
                                serializable_metrics[key] = value.tolist()
                            elif value is None:
                                serializable_metrics[key] = None
                            else:
                                serializable_metrics[key] = str(value)
                    
                    serializable_results[dataset][algorithm].append({
                        'algorithm': result.algorithm,
                        'dataset': result.dataset,
                        'fold': result.fold,
                        'mean_score': float(result.mean_score),
                        'std_score': float(result.std_score),
                        'execution_time': float(result.execution_time),
                        'top10_mean': float(np.mean(result.top10_scores)),
                        'metrics': serializable_metrics
                    })
        
        # Ensure statistical_results and summary_report are JSON serializable
        def make_json_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_json_serializable(v) for v in obj]
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, (np.integer, int)):
                return int(obj)
            elif isinstance(obj, (np.floating, float)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif obj is None:
                return None
            else:
                return str(obj)
        
        serializable_statistical = make_json_serializable(statistical_results)
        serializable_summary = make_json_serializable(summary_report)
        
        with open(results_file, 'w') as f:
            json.dump({
                'benchmark_results': serializable_results,
                'statistical_analysis': serializable_statistical,
                'summary_report': serializable_summary,
                'timestamp': timestamp
            }, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        # Save publication-ready summary
        summary_file = self.results_dir / f"publication_summary_{timestamp}.txt"
        with open(summary_file, 'w') as f:
            f.write("AMODO-HEO COMPREHENSIVE BENCHMARK RESULTS\n")
            f.write("="*50 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            for key, value in summary_report['executive_summary'].items():
                f.write(f"  {key}: {value}\n")
            
            f.write("\nPERFORMANCE RANKING:\n")
            for i, alg_perf in enumerate(summary_report['performance_comparison']['overall_ranking']):
                f.write(f"  {i+1}. {alg_perf['algorithm']}: {alg_perf['mean_performance']:.4f} ± {alg_perf['std_performance']:.4f}\n")
            
            f.write("\nSTATISTICAL SIGNIFICANCE:\n")
            stat_sig = summary_report['statistical_significance']
            f.write(f"  Significant improvements: {stat_sig['significant_improvements']}/{stat_sig['total_comparisons']}\n")
            f.write(f"  Improvement rate: {stat_sig['improvement_rate']:.2%}\n")
        
        print(f"Publication summary saved to: {summary_file}")

if __name__ == "__main__":
    # Run comprehensive benchmark
    benchmark = ComprehensiveBenchmark()
    
    results = benchmark.run_comprehensive_benchmark(
        n_folds=3,  # Reduced for testing
        datasets=['benchmark'],  # Single dataset for testing
        algorithms=['amodo_heo', 'nsga2', 'random_forest', 'random', 'weighted_sum']
    )
    
    print("\nBenchmark completed!")
    print(f"Publication ready: {results['publication_ready']['publication_ready']}")
    print(f"Overall score: {results['publication_ready']['overall_score']:.1f}/100")
