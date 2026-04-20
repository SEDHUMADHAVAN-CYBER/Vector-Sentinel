"""
VectorSentinel: Adaptive SIEM Rule Optimization using PSO and KS Drift Detection
Research Implementation for 2-Group Comparison Study
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Callable, Optional
from collections import deque
import random
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class LogEvent:
    """SIEM log event representation"""
    timestamp: datetime
    command: str
    user: str
    process: str
    parent_process: str
    network_activity: float
    file_access_count: int
    privilege_escalation: bool
    is_malicious: bool = False
    features: np.ndarray = field(default_factory=lambda: np.zeros(5))


@dataclass
class DetectionRule:
    """SIEM detection rule with threshold parameters"""
    name: str
    weights: np.ndarray
    threshold: float
    description: str = ""
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    def evaluate(self, features: np.ndarray) -> bool:
        """Evaluate if features trigger the rule"""
        score = np.dot(features, self.weights)
        return score >= self.threshold

    def get_metrics(self) -> Dict:
        """Calculate detection metrics"""
        total = self.true_positives + self.false_positives + self.false_negatives + self.true_negatives
        if total == 0:
            return {"precision": 0, "recall": 0, "f1": 0, "fpr": 0, "accuracy": 0}

        precision = self.true_positives / (self.true_positives + self.false_positives) if (self.true_positives + self.false_positives) > 0 else 0
        recall = self.true_positives / (self.true_positives + self.false_negatives) if (self.true_positives + self.false_negatives) > 0 else 0
        fpr = self.false_positives / (self.false_positives + self.true_negatives) if (self.false_positives + self.true_negatives) > 0 else 0
        accuracy = (self.true_positives + self.true_negatives) / total if total > 0 else 0

        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "accuracy": accuracy,
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "tn": self.true_negatives
        }


@dataclass
class Particle:
    """PSO Particle representation"""
    position: np.ndarray
    velocity: np.ndarray
    best_position: np.ndarray
    best_fitness: float = float('-inf')


# ============================================================================
# PARTICLE SWARM OPTIMIZATION
# ============================================================================

class PSOOptimizer:
    """Particle Swarm Optimization for rule threshold tuning"""

    def __init__(
        self,
        n_particles: int = 30,
        n_dimensions: int = 5,
        max_iterations: int = 100,
        w: float = 0.7,  # inertia weight
        c1: float = 1.5,  # cognitive coefficient
        c2: float = 1.5,  # social coefficient
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ):
        self.n_particles = n_particles
        self.n_dimensions = n_dimensions
        self.max_iterations = max_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.bounds = bounds

        self.global_best_position: Optional[np.ndarray] = None
        self.global_best_fitness: float = float('-inf')
        self.particles: List[Particle] = []
        self.fitness_history: List[float] = []

    def _initialize_particles(self):
        """Initialize particle swarm with random positions and velocities"""
        self.particles = []
        for _ in range(self.n_particles):
            if self.bounds:
                low, high = self.bounds
                position = np.random.uniform(low, high, self.n_dimensions)
                velocity = np.random.uniform(-abs(high - low), abs(high - low), self.n_dimensions)
            else:
                position = np.random.randn(self.n_dimensions)
                velocity = np.random.randn(self.n_dimensions) * 0.1

            particle = Particle(
                position=position.copy(),
                velocity=velocity.copy(),
                best_position=position.copy()
            )
            self.particles.append(particle)

    def _evaluate_fitness(
        self,
        position: np.ndarray,
        training_data: List[Tuple[np.ndarray, bool]]
    ) -> float:
        """Evaluate fitness of a position (rule weights)"""
        weights = position[:-1] if len(position) > 1 else position
        threshold = position[-1] if len(position) > 1 else 0.5

        tp, fp, fn, tn = 0, 0, 0, 0

        for features, is_malicious in training_data:
            score = np.dot(features, weights)
            detected = score >= threshold

            if detected and is_malicious:
                tp += 1
            elif detected and not is_malicious:
                fp += 1
            elif not detected and is_malicious:
                fn += 1
            else:
                tn += 1

        # Fitness: F1 score weighted by recall (prioritize catching attacks)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        # Multi-objective fitness function
        alpha = 0.4  # precision weight
        beta = 0.5   # recall weight
        gamma = 0.1  # specificity weight (reduce FPs)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        fitness = alpha * precision + beta * recall + gamma * specificity

        # Penalize extreme thresholds
        if threshold < 0.1 or threshold > 0.9:
            fitness *= 0.8

        return fitness

    def optimize(
        self,
        training_data: List[Tuple[np.ndarray, bool]],
        callback: Optional[Callable] = None
    ) -> Tuple[np.ndarray, float]:
        """Run PSO optimization"""
        self._initialize_particles()

        # Evaluate initial positions
        for particle in self.particles:
            fitness = self._evaluate_fitness(particle.position, training_data)
            particle.best_fitness = fitness

            if fitness > self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = particle.position.copy()

        # PSO iterations
        for iteration in range(self.max_iterations):
            for particle in self.particles:
                # Update velocity
                r1, r2 = np.random.rand(self.n_dimensions), np.random.rand(self.n_dimensions)

                cognitive = self.c1 * r1 * (particle.best_position - particle.position)
                social = self.c2 * r2 * (self.global_best_position - particle.position)

                particle.velocity = (
                    self.w * particle.velocity +
                    cognitive +
                    social
                )

                # Update position
                particle.position += particle.velocity

                # Apply bounds
                if self.bounds:
                    low, high = self.bounds
                    particle.position = np.clip(particle.position, low, high)

                # Evaluate new position
                fitness = self._evaluate_fitness(particle.position, training_data)

                # Update personal best
                if fitness > particle.best_fitness:
                    particle.best_fitness = fitness
                    particle.best_position = particle.position.copy()

                    # Update global best
                    if fitness > self.global_best_fitness:
                        self.global_best_fitness = fitness
                        self.global_best_position = particle.position.copy()

            self.fitness_history.append(self.global_best_fitness)

            if callback:
                callback(iteration, self.global_best_fitness, self.global_best_position)

            # Early stopping if converged
            if iteration > 20 and np.std(self.fitness_history[-20:]) < 0.001:
                break

        return self.global_best_position, self.global_best_fitness


# ============================================================================
# KOLMOGOROV-SMIRNOV DRIFT DETECTION
# ============================================================================

class KSDriftDetector:
    """Kolmogorov-Smirnov test for detecting distribution drift in log streams"""

    def __init__(
        self,
        window_size: int = 1000,
        reference_window_size: int = 2000,
        drift_threshold: float = 0.05,
        n_features: int = 5
    ):
        self.window_size = window_size
        self.reference_window_size = reference_window_size
        self.drift_threshold = drift_threshold
        self.n_features = n_features

        self.reference_windows: List[deque] = [deque(maxlen=reference_window_size) for _ in range(n_features)]
        self.current_windows: List[deque] = [deque(maxlen=window_size) for _ in range(n_features)]

        self.reference_established = False
        self.drift_scores: List[List[float]] = [[] for _ in range(n_features)]
        self.drift_detected_count = 0

    def add_sample(self, features: np.ndarray) -> Tuple[bool, List[float]]:
        """Add sample and check for drift"""
        drift_detected = False
        p_values = []

        for i in range(self.n_features):
            if i < len(features):
                self.current_windows[i].append(features[i])

                if not self.reference_established:
                    self.reference_windows[i].append(features[i])
                    if len(self.reference_windows[i]) >= self.reference_window_size:
                        self.reference_established = True
                else:
                    # Perform KS test
                    if len(self.current_windows[i]) >= self.window_size:
                        statistic, p_value = stats.ks_2samp(
                            list(self.reference_windows[i]),
                            list(self.current_windows[i])
                        )
                        p_values.append(p_value)

                        if p_value < self.drift_threshold:
                            drift_detected = True
                            self.drift_scores[i].append(statistic)

        if drift_detected:
            self.drift_detected_count += 1

        return drift_detected, p_values

    def update_reference(self, features_list: Optional[List[np.ndarray]] = None):
        """Update reference distribution"""
        if features_list:
            for i in range(self.n_features):
                if i < len(features_list[0]):
                    self.reference_windows[i].clear()
                    for features in features_list[-self.reference_window_size:]:
                        self.reference_windows[i].append(features[i])
        else:
            # Use current windows as new reference
            for i in range(self.n_features):
                self.reference_windows[i] = deque(self.current_windows[i], maxlen=self.reference_window_size)

        self.current_windows = [deque(maxlen=self.window_size) for _ in range(self.n_features)]
        self.drift_detected_count = 0


# ============================================================================
# SIEM RULE ENGINE
# ============================================================================

class SIEMRuleEngine:
    """SIEM Rule Engine with static and adaptive rule support"""

    def __init__(self, mode: str = "static"):
        self.mode = mode  # "static" or "adaptive"
        self.rules: List[DetectionRule] = []
        self.pso_optimizer = PSOOptimizer(
            n_particles=30,
            n_dimensions=6,  # 5 feature weights + 1 threshold
            max_iterations=50,
            bounds=(np.zeros(6), np.ones(6))
        )
        self.drift_detector = KSDriftDetector()
        self.training_buffer: List[Tuple[np.ndarray, bool]] = []
        self.buffer_size = 500
        self.reoptimization_interval = 1000
        self.samples_since_optimization = 0
        self.optimization_history: List[Dict] = []

    def add_rule(self, rule: DetectionRule):
        """Add a detection rule"""
        self.rules.append(rule)

    def process_event(self, event: LogEvent) -> List[DetectionRule]:
        """Process a log event and return triggered rules"""
        triggered = []

        # Add to training buffer for PSO
        if self.mode == "adaptive":
            self.training_buffer.append((event.features, event.is_malicious))
            if len(self.training_buffer) > self.buffer_size:
                self.training_buffer.pop(0)

            self.samples_since_optimization += 1

            # Check for drift
            drift_detected, p_values = self.drift_detector.add_sample(event.features)

            if drift_detected or self.samples_since_optimization >= self.reoptimization_interval:
                if len(self.training_buffer) >= 100:  # Minimum samples for optimization
                    self._reoptimize_rules()
                    self.drift_detector.update_reference()
                    self.samples_since_optimization = 0

        # Evaluate rules
        for rule in self.rules:
            triggered_flag = rule.evaluate(event.features)

            # Update metrics
            if triggered_flag and event.is_malicious:
                rule.true_positives += 1
            elif triggered_flag and not event.is_malicious:
                rule.false_positives += 1
            elif not triggered_flag and event.is_malicious:
                rule.false_negatives += 1
            else:
                rule.true_negatives += 1

            if triggered_flag:
                triggered.append(rule)

        return triggered

    def _reoptimize_rules(self):
        """Reoptimize rule parameters using PSO"""
        print(f"[ADAPTIVE] Reoptimizing rules at sample {self.samples_since_optimization}")

        for rule in self.rules:
            # Run PSO optimization
            best_position, best_fitness = self.pso_optimizer.optimize(self.training_buffer)

            # Update rule parameters
            rule.weights = best_position[:-1]
            rule.threshold = best_position[-1]

            # Log optimization
            self.optimization_history.append({
                "timestamp": datetime.now().isoformat(),
                "rule": rule.name,
                "fitness": best_fitness,
                "weights": rule.weights.tolist(),
                "threshold": float(rule.threshold)
            })

    def get_aggregate_metrics(self) -> Dict:
        """Get aggregate metrics across all rules"""
        all_metrics = [rule.get_metrics() for rule in self.rules]

        if not all_metrics:
            return {}

        return {
            "avg_precision": np.mean([m["precision"] for m in all_metrics]),
            "avg_recall": np.mean([m["recall"] for m in all_metrics]),
            "avg_f1": np.mean([m["f1"] for m in all_metrics]),
            "avg_fpr": np.mean([m["fpr"] for m in all_metrics]),
            "total_tp": sum([m["tp"] for m in all_metrics]),
            "total_fp": sum([m["fp"] for m in all_metrics]),
            "total_fn": sum([m["fn"] for m in all_metrics]),
            "total_tn": sum([m["tn"] for m in all_metrics]),
        }


# ============================================================================
# DATA GENERATION WITH CONCEPT DRIFT
# ============================================================================

class LogDataGenerator:
    """Generate synthetic SIEM log data with configurable concept drift"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        self.benign_commands = [
            "ls", "cd", "pwd", "cat", "grep", "find", "ps", "top",
            "mkdir", "cp", "mv", "rm", "chmod", "chown", "ssh", "scp"
        ]

        self.suspicious_commands = [
            "nc", "nmap", "metasploit", "mimikatz", "powersploit",
            "empire", "cobaltstrike", "bloodhound", "sharphound"
        ]

        self.normal_users = ["admin", "user1", "user2", "developer", "analyst"]
        self.system_users = ["SYSTEM", "NT AUTHORITY", "root", "daemon"]

    def _generate_benign_event(self, timestamp: datetime) -> LogEvent:
        """Generate a benign log event"""
        return LogEvent(
            timestamp=timestamp,
            command=random.choice(self.benign_commands),
            user=random.choice(self.normal_users),
            process=random.choice(["bash", "zsh", "powershell", "cmd.exe"]),
            parent_process=random.choice(["explorer.exe", "systemd", "init"]),
            network_activity=np.random.exponential(0.1),
            file_access_count=np.random.poisson(2),
            privilege_escalation=False,
            is_malicious=False,
            features=np.array([
                np.random.beta(2, 5),  # command_risk_score
                np.random.beta(5, 2),  # user_trust_score
                np.random.exponential(0.1),  # network_anomaly
                np.random.poisson(2) / 10,  # file_access_rate
                0.0  # priv_esc_indicator
            ])
        )

    def _generate_malicious_event(
        self,
        timestamp: datetime,
        attack_profile: str = "default"
    ) -> LogEvent:
        """Generate a malicious log event with attack profile characteristics"""

        # Different attack profiles have different feature distributions
        profiles = {
            "default": {
                "cmd_risk": (5, 2),
                "user_trust": (2, 5),
                "network": 0.5,
                "file_access": 8,
                "priv_esc": 0.3
            },
            "lateral_movement": {
                "cmd_risk": (6, 2),
                "user_trust": (1, 6),
                "network": 1.2,
                "file_access": 3,
                "priv_esc": 0.1
            },
            "privilege_escalation": {
                "cmd_risk": (5, 3),
                "user_trust": (2, 5),
                "network": 0.2,
                "file_access": 5,
                "priv_esc": 0.9
            },
            "data_exfiltration": {
                "cmd_risk": (4, 3),
                "user_trust": (2, 5),
                "network": 2.0,
                "file_access": 15,
                "priv_esc": 0.2
            }
        }

        profile = profiles.get(attack_profile, profiles["default"])

        return LogEvent(
            timestamp=timestamp,
            command=random.choice(self.suspicious_commands),
            user=random.choice(self.system_users),
            process=random.choice(["powershell.exe", "cmd.exe", "bash", "python"]),
            parent_process=random.choice(["services.exe", "svchost.exe", "cron"]),
            network_activity=np.random.exponential(profile["network"]),
            file_access_count=np.random.poisson(profile["file_access"]),
            privilege_escalation=random.random() < profile["priv_esc"],
            is_malicious=True,
            features=np.array([
                np.random.beta(*profile["cmd_risk"]),
                np.random.beta(*profile["user_trust"]),
                np.random.exponential(profile["network"]),
                np.random.poisson(profile["file_access"]) / 10,
                1.0 if random.random() < profile["priv_esc"] else 0.5
            ])
        )

    def generate_stream(
        self,
        n_events: int = 10000,
        attack_rate: float = 0.1,
        drift_points: Optional[List[int]] = None,
        drift_profiles: Optional[List[str]] = None
    ) -> List[LogEvent]:
        """
        Generate a stream of log events with concept drift at specified points
        """
        events = []
        current_profile = "default"
        current_time = datetime.now()

        drift_points = drift_points or []
        drift_profiles = drift_profiles or []

        for i in range(n_events):
            # Check if we hit a drift point
            if drift_points and i in drift_points:
                idx = drift_points.index(i)
                if idx < len(drift_profiles):
                    current_profile = drift_profiles[idx]
                    print(f"[DRIFT] Attack profile changed to '{current_profile}' at event {i}")

            current_time += timedelta(milliseconds=random.randint(10, 1000))

            if random.random() < attack_rate:
                event = self._generate_malicious_event(current_time, current_profile)
            else:
                event = self._generate_benign_event(current_time)

            events.append(event)

        return events


# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

class ExperimentRunner:
    """Run comparison experiments between static and adaptive detection"""

    def __init__(self):
        self.results: Dict[str, any] = {}

    def run_comparison(
        self,
        n_events: int = 10000,
        attack_rate: float = 0.15,
        drift_points: List[int] = [3000, 6000],
        drift_profiles: List[str] = ["lateral_movement", "data_exfiltration"],
        seed: int = 42
    ) -> Dict:
        """
        Run 2-group comparison: Static vs PSO+KS Adaptive Detection
        """
        print("=" * 70)
        print("VectorSentinel: SIEM Rule Optimization Experiment")
        print("=" * 70)
        print(f"Configuration: {n_events} events, {attack_rate*100}% attack rate")
        print(f"Drift points: {drift_points}")
        print(f"Drift profiles: {drift_profiles}")
        print("=" * 70)

        # Generate test data
        generator = LogDataGenerator(seed=seed)
        events = generator.generate_stream(
            n_events=n_events,
            attack_rate=attack_rate,
            drift_points=drift_points,
            drift_profiles=drift_profiles
        )

        # Split into training and testing
        train_size = 1000
        train_events = events[:train_size]
        test_events = events[train_size:]

        # Initialize both engines with same initial rules
        initial_weights = np.array([0.4, 0.3, 0.3, 0.2, 0.5])
        initial_threshold = 0.6

        # GROUP 1: Static Rule Engine
        static_engine = SIEMRuleEngine(mode="static")
        static_rule = DetectionRule(
            name="Static_Command_Execution_Rule",
            weights=initial_weights.copy(),
            threshold=initial_threshold,
            description="Static threshold-based detection"
        )
        static_engine.add_rule(static_rule)

        # GROUP 2: Adaptive (PSO + KS Drift) Engine
        adaptive_engine = SIEMRuleEngine(mode="adaptive")
        adaptive_rule = DetectionRule(
            name="Adaptive_PSO_KS_Rule",
            weights=initial_weights.copy(),
            threshold=initial_threshold,
            description="PSO-optimized with KS drift detection"
        )
        adaptive_engine.add_rule(adaptive_rule)

        # Pre-train adaptive engine
        print("\n[PRE-TRAINING] Optimizing adaptive rule...")
        for event in train_events:
            adaptive_engine.training_buffer.append((event.features, event.is_malicious))

        adaptive_engine._reoptimize_rules()

        # Reset metrics for fair comparison
        for rule in static_engine.rules:
            rule.true_positives = rule.false_positives = 0
            rule.false_negatives = rule.true_negatives = 0

        for rule in adaptive_engine.rules:
            rule.true_positives = rule.false_positives = 0
            rule.false_negatives = rule.true_negatives = 0

        # Run test on both engines
        print("\n[TESTING] Running evaluation...")

        static_detections = []
        adaptive_detections = []

        for i, event in enumerate(test_events):
            if i % 1000 == 0:
                print(f"  Processed {i}/{len(test_events)} events...")

            static_triggered = static_engine.process_event(event)
            adaptive_triggered = adaptive_engine.process_event(event)

            static_detections.append(len(static_triggered) > 0)
            adaptive_detections.append(len(adaptive_triggered) > 0)

        # Collect results
        static_metrics = static_engine.get_aggregate_metrics()
        adaptive_metrics = adaptive_engine.get_aggregate_metrics()

        # Calculate per-segment metrics (before drift, after drift 1, after drift 2)
        segment_results = self._analyze_segments(
            test_events, static_detections, adaptive_detections, drift_points, train_size
        )

        results = {
            "configuration": {
                "n_events": n_events,
                "attack_rate": attack_rate,
                "drift_points": drift_points,
                "drift_profiles": drift_profiles,
                "seed": seed
            },
            "static": {
                "metrics": static_metrics,
                "final_rule_params": {
                    "weights": static_rule.weights.tolist(),
                    "threshold": float(static_rule.threshold)
                }
            },
            "adaptive": {
                "metrics": adaptive_metrics,
                "final_rule_params": {
                    "weights": adaptive_rule.weights.tolist(),
                    "threshold": float(adaptive_rule.threshold)
                },
                "optimization_history": adaptive_engine.optimization_history,
                "drift_detection_count": adaptive_engine.drift_detector.drift_detected_count
            },
            "segment_analysis": segment_results,
            "improvement": {
                "f1_improvement": (
                    (adaptive_metrics.get("avg_f1", 0) - static_metrics.get("avg_f1", 0))
                    / static_metrics.get("avg_f1", 1) * 100 if static_metrics.get("avg_f1", 0) > 0 else 0
                ),
                "fpr_reduction": (
                    (static_metrics.get("avg_fpr", 0) - adaptive_metrics.get("avg_fpr", 0))
                    / static_metrics.get("avg_fpr", 1) * 100 if static_metrics.get("avg_fpr", 0) > 0 else 0
                )
            }
        }

        self.results = results
        return results

    def _analyze_segments(
        self,
        events: List[LogEvent],
        static_detections: List[bool],
        adaptive_detections: List[bool],
        drift_points: List[int],
        train_size: int
    ) -> Dict:
        """Analyze performance in different drift segments"""
        segments = []

        # Define segments
        boundaries = [0] + [p - train_size for p in drift_points] + [len(events)]

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]

            segment_events = events[start:end]
            segment_static = static_detections[start:end]
            segment_adaptive = adaptive_detections[start:end]

            # Calculate metrics for this segment
            tp_static = sum(1 for e, d in zip(segment_events, segment_static) if e.is_malicious and d)
            fp_static = sum(1 for e, d in zip(segment_events, segment_static) if not e.is_malicious and d)
            fn_static = sum(1 for e, d in zip(segment_events, segment_static) if e.is_malicious and not d)

            tp_adaptive = sum(1 for e, d in zip(segment_events, segment_adaptive) if e.is_malicious and d)
            fp_adaptive = sum(1 for e, d in zip(segment_events, segment_adaptive) if not e.is_malicious and d)
            fn_adaptive = sum(1 for e, d in zip(segment_events, segment_adaptive) if e.is_malicious and not d)

            precision_static = tp_static / (tp_static + fp_static) if (tp_static + fp_static) > 0 else 0
            recall_static = tp_static / (tp_static + fn_static) if (tp_static + fn_static) > 0 else 0
            f1_static = 2 * precision_static * recall_static / (precision_static + recall_static) if (precision_static + recall_static) > 0 else 0

            precision_adaptive = tp_adaptive / (tp_adaptive + fp_adaptive) if (tp_adaptive + fp_adaptive) > 0 else 0
            recall_adaptive = tp_adaptive / (tp_adaptive + fn_adaptive) if (tp_adaptive + fn_adaptive) > 0 else 0
            f1_adaptive = 2 * precision_adaptive * recall_adaptive / (precision_adaptive + recall_adaptive) if (precision_adaptive + recall_adaptive) > 0 else 0

            segments.append({
                "segment": i,
                "start": start + train_size,
                "end": end + train_size,
                "static_f1": f1_static,
                "adaptive_f1": f1_adaptive,
                "f1_improvement": (f1_adaptive - f1_static) / f1_static * 100 if f1_static > 0 else 0,
                "static_recall": recall_static,
                "adaptive_recall": recall_adaptive
            })

        return {"segments": segments}

    def print_report(self):
        """Print formatted experiment report"""
        if not self.results:
            print("No results to display. Run experiment first.")
            return

        r = self.results

        print("\n" + "=" * 70)
        print("EXPERIMENT RESULTS")
        print("=" * 70)

        print("\n--- STATIC RULE (Baseline) ---")
        sm = r["static"]["metrics"]
        print(f"  Precision:  {sm.get('avg_precision', 0):.4f}")
        print(f"  Recall:     {sm.get('avg_recall', 0):.4f}")
        print(f"  F1-Score:   {sm.get('avg_f1', 0):.4f}")
        print(f"  FPR:        {sm.get('avg_fpr', 0):.4f}")
        print(f"  Final Weights: {[f'{w:.3f}' for w in r['static']['final_rule_params']['weights']]}")
        print(f"  Final Threshold: {r['static']['final_rule_params']['threshold']:.4f}")

        print("\n--- ADAPTIVE RULE (PSO + KS Drift) ---")
        am = r["adaptive"]["metrics"]
        print(f"  Precision:  {am.get('avg_precision', 0):.4f}")
        print(f"  Recall:     {am.get('avg_recall', 0):.4f}")
        print(f"  F1-Score:   {am.get('avg_f1', 0):.4f}")
        print(f"  FPR:        {am.get('avg_fpr', 0):.4f}")
        print(f"  Drift Detections: {r['adaptive']['drift_detection_count']}")
        print(f"  Optimizations: {len(r['adaptive']['optimization_history'])}")
        print(f"  Final Weights: {[f'{w:.3f}' for w in r['adaptive']['final_rule_params']['weights']]}")
        print(f"  Final Threshold: {r['adaptive']['final_rule_params']['threshold']:.4f}")

        print("\n--- SEGMENT ANALYSIS ---")
        for seg in r["segment_analysis"]["segments"]:
            print(f"\n  Segment {seg['segment']} (events {seg['start']}-{seg['end']}):")
            print(f"    Static F1:    {seg['static_f1']:.4f}")
            print(f"    Adaptive F1:  {seg['adaptive_f1']:.4f}")
            print(f"    Improvement:  {seg['f1_improvement']:+.2f}%")

        print("\n--- OVERALL IMPROVEMENT ---")
        print(f"  F1-Score Improvement: {r['improvement']['f1_improvement']:+.2f}%")
        print(f"  FPR Reduction:        {r['improvement']['fpr_reduction']:+.2f}%")

        print("\n" + "=" * 70)

    def save_results(self, filename: str = "experiment_results.json"):
        """Save results to JSON file"""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"Results saved to {filename}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Run the VectorSentinel experiment"""
    runner = ExperimentRunner()

    # Run experiment with multiple drift points
    results = runner.run_comparison(
        n_events=15000,
        attack_rate=0.12,
        drift_points=[5000, 10000],
        drift_profiles=["lateral_movement", "privilege_escalation"],
        seed=42
    )

    runner.print_report()
    runner.save_results("vectorsentinel_results.json")

    return results


if __name__ == "__main__":
    main()
