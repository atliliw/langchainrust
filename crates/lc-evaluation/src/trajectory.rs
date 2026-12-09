//! Agent trajectory evaluation.
//!
//! Pointwise evaluators score the final answer; a trajectory evaluator scores
//! *how the agent got there*: which tools it called, with which arguments, and
//! how many steps it took. It is deliberately independent of any specific agent
//! implementation — callers record a [`Trajectory`] from their run and score it.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One tool invocation recorded from an agent run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryStep {
    /// Tool name as called.
    pub tool: String,
    /// Arguments passed to the tool.
    pub arguments: Value,
}

impl TrajectoryStep {
    /// Creates a step.
    pub fn new(tool: impl Into<String>, arguments: Value) -> Self {
        Self {
            tool: tool.into(),
            arguments,
        }
    }
}

/// One tool invocation the run was expected to make.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolExpectation {
    /// Expected tool name.
    pub tool: String,
    /// Arguments that must be present and equal.
    pub required_arguments: Vec<(String, Value)>,
}

impl ToolExpectation {
    /// Creates an expectation with no required arguments.
    pub fn new(tool: impl Into<String>) -> Self {
        Self {
            tool: tool.into(),
            required_arguments: Vec::new(),
        }
    }

    /// Requires `name` to equal `value`.
    pub fn with_argument(mut self, name: impl Into<String>, value: Value) -> Self {
        self.required_arguments.push((name.into(), value));
        self
    }
}

/// A recorded agent run plus the expectations to score it against.
#[derive(Debug, Clone, Default)]
pub struct Trajectory {
    /// Tool calls the agent actually made, in order.
    pub steps: Vec<TrajectoryStep>,
    /// Tool calls the task expected.
    pub expected: Vec<ToolExpectation>,
    /// Final answer produced by the agent.
    pub final_answer: String,
    /// Optional reference answer.
    pub reference_answer: Option<String>,
}

/// Score breakdown for one trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryScore {
    /// Fraction of actual tool calls that matched an expected call.
    pub tool_precision: f64,
    /// Fraction of expected calls that were made.
    pub tool_recall: f64,
    /// Harmonic mean of precision and recall.
    pub tool_f1: f64,
    /// Fraction of required arguments matched on matched calls.
    pub argument_accuracy: f64,
    /// `1.0` when the run used no more steps than expected.
    pub step_efficiency: f64,
    /// `1.0` / `0.0` answer match when a reference exists.
    pub answer_match: Option<f64>,
    /// Weighted total in `0..=1`.
    pub score: f64,
    /// Whether the run reached the pass threshold **and** was structurally
    /// complete: every expected tool was called with all required arguments.
    pub passed: bool,
}

/// Weights and pass threshold for [`TrajectoryEvaluator`].
#[derive(Debug, Clone)]
pub struct TrajectoryEvaluator {
    pass_threshold: f64,
    tool_weight: f64,
    argument_weight: f64,
    step_weight: f64,
    answer_weight: f64,
}

impl Default for TrajectoryEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

impl TrajectoryEvaluator {
    /// Creates an evaluator with tool/argument/step/answer weights
    /// `0.4 / 0.3 / 0.2 / 0.1` and a `0.8` pass threshold.
    pub fn new() -> Self {
        Self {
            pass_threshold: 0.8,
            tool_weight: 0.4,
            argument_weight: 0.3,
            step_weight: 0.2,
            answer_weight: 0.1,
        }
    }

    /// Sets the pass threshold (clamped to `0..=1`).
    pub fn with_pass_threshold(mut self, threshold: f64) -> Self {
        if !threshold.is_nan() {
            self.pass_threshold = threshold.clamp(0.0, 1.0);
        }
        self
    }

    /// Overrides the four component weights (each clamped to `>= 0`).
    pub fn with_weights(mut self, tool: f64, argument: f64, step: f64, answer: f64) -> Self {
        self.tool_weight = tool.max(0.0);
        self.argument_weight = argument.max(0.0);
        self.step_weight = step.max(0.0);
        self.answer_weight = answer.max(0.0);
        self
    }

    /// Scores `trajectory`.
    pub fn evaluate(&self, trajectory: &Trajectory) -> TrajectoryScore {
        let matched = match_steps(&trajectory.steps, &trajectory.expected);

        let (tool_precision, tool_recall, tool_f1) = if matched.is_empty() {
            if trajectory.expected.is_empty() && trajectory.steps.is_empty() {
                (1.0, 1.0, 1.0)
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            let precision = matched.len() as f64 / trajectory.steps.len().max(1) as f64;
            let recall = matched.len() as f64 / trajectory.expected.len().max(1) as f64;
            let f1 = if precision + recall == 0.0 {
                0.0
            } else {
                2.0 * precision * recall / (precision + recall)
            };
            (precision, recall, f1)
        };

        let argument_accuracy = if matched.is_empty() {
            if trajectory.expected.is_empty() {
                // Nothing was expected and nothing was called: the empty
                // argument set is fully correct.
                1.0
            } else {
                0.0
            }
        } else {
            let total: usize = matched
                .iter()
                .map(|(_, expected)| expected.required_arguments.len())
                .sum();
            if total == 0 {
                1.0
            } else {
                let correct: usize = matched
                    .iter()
                    .map(|(actual, expected)| {
                        expected
                            .required_arguments
                            .iter()
                            .filter(|(name, value)| {
                                actual
                                    .arguments
                                    .get(name)
                                    .is_some_and(|actual_value| actual_value == value)
                            })
                            .count()
                    })
                    .sum();
                correct as f64 / total as f64
            }
        };

        let step_efficiency = if trajectory.expected.is_empty() {
            if trajectory.steps.is_empty() {
                1.0
            } else {
                1.0 / trajectory.steps.len() as f64
            }
        } else if trajectory.steps.is_empty() {
            0.0
        } else {
            (trajectory.expected.len() as f64 / trajectory.steps.len() as f64).min(1.0)
        };

        let answer_match = trajectory.reference_answer.as_ref().map(|reference| {
            if normalize(reference) == normalize(&trajectory.final_answer) {
                1.0
            } else {
                0.0
            }
        });

        let mut weight_sum = self.tool_weight + self.argument_weight + self.step_weight;
        let mut total = self.tool_weight * tool_f1
            + self.argument_weight * argument_accuracy
            + self.step_weight * step_efficiency;
        if let Some(match_score) = answer_match {
            weight_sum += self.answer_weight;
            total += self.answer_weight * match_score;
        }
        let score = if weight_sum > 0.0 {
            total / weight_sum
        } else {
            0.0
        };

        TrajectoryScore {
            tool_precision,
            tool_recall,
            tool_f1,
            argument_accuracy,
            step_efficiency,
            answer_match,
            score,
            // A high weighted average must not hide an incomplete run: missing
            // an expected tool or passing wrong required arguments fails even
            // when the remaining components are perfect.
            passed: score >= self.pass_threshold && tool_recall >= 1.0 && argument_accuracy >= 1.0,
        }
    }
}

fn match_steps<'a>(
    steps: &'a [TrajectoryStep],
    expected: &'a [ToolExpectation],
) -> Vec<(&'a TrajectoryStep, &'a ToolExpectation)> {
    if steps.is_empty() || expected.is_empty() {
        return Vec::new();
    }

    // Choose the pairing that is best for the group, not for each expectation
    // in isolation: a greedy first-come match can consume the only call that
    // fully satisfies a later expectation. Weights are lexicographic — one
    // extra matched call always outweighs any number of argument matches — and
    // the assignment is solved with the Hungarian algorithm.
    let total_required: usize = expected
        .iter()
        .map(|expectation| expectation.required_arguments.len())
        .sum();
    let matched_weight = total_required as i64 + 1;
    const INCOMPATIBLE: i64 = -1_000_000_000;

    let size = expected.len().max(steps.len());
    let mut weights = vec![vec![0_i64; size]; size];
    for (row, expectation) in expected.iter().enumerate() {
        for (column, step) in steps.iter().enumerate() {
            weights[row][column] = if step.tool == expectation.tool {
                let matched_arguments = expectation
                    .required_arguments
                    .iter()
                    .filter(|(name, value)| {
                        step.arguments
                            .get(name)
                            .is_some_and(|actual| actual == value)
                    })
                    .count();
                matched_weight + matched_arguments as i64
            } else {
                INCOMPATIBLE
            };
        }
    }

    let assignment = hungarian_max(&weights);
    let mut matched = Vec::new();
    for (row, &column) in assignment.iter().enumerate().take(expected.len()) {
        if column < steps.len() && weights[row][column] > 0 {
            matched.push((&steps[column], &expected[row]));
        }
    }
    matched
}

/// Maximum-weight perfect matching on a square matrix.
///
/// Returns the column assigned to each row. Standard shortest augmenting-path
/// Hungarian algorithm with potentials (`O(n^3)`).
fn hungarian_max(weights: &[Vec<i64>]) -> Vec<usize> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    // Potentials and matching, 1-indexed like the classic formulation.
    let mut row_potential = vec![0_i64; n + 1];
    let mut column_potential = vec![0_i64; n + 1];
    let mut matched_row = vec![0_usize; n + 1];
    let mut previous_column = vec![0_usize; n + 1];

    for row in 1..=n {
        matched_row[0] = row;
        let mut column = 0_usize;
        let mut minimum = vec![i64::MAX; n + 1];
        let mut used = vec![false; n + 1];

        loop {
            used[column] = true;
            let current_row = matched_row[column];
            let mut delta = i64::MAX;
            let mut next_column = 0_usize;
            for candidate in 1..=n {
                if used[candidate] {
                    continue;
                }
                // Negated cost because the classic algorithm minimizes.
                let cost = -weights[current_row - 1][candidate - 1]
                    - row_potential[current_row]
                    - column_potential[candidate];
                if cost < minimum[candidate] {
                    minimum[candidate] = cost;
                    previous_column[candidate] = column;
                }
                if minimum[candidate] < delta {
                    delta = minimum[candidate];
                    next_column = candidate;
                }
            }
            for candidate in 0..=n {
                if used[candidate] {
                    row_potential[matched_row[candidate]] += delta;
                    column_potential[candidate] -= delta;
                } else if minimum[candidate] != i64::MAX {
                    minimum[candidate] -= delta;
                }
            }
            column = next_column;
            if matched_row[column] == 0 {
                break;
            }
        }

        // Augment along the alternating path.
        loop {
            let prior = previous_column[column];
            matched_row[column] = matched_row[prior];
            column = prior;
            if column == 0 {
                break;
            }
        }
    }

    let mut assignment = vec![usize::MAX; n];
    for column in 1..=n {
        if matched_row[column] != 0 {
            assignment[matched_row[column] - 1] = column - 1;
        }
    }
    assignment
}

fn normalize(value: &str) -> String {
    value.trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn perfect() -> Trajectory {
        Trajectory {
            steps: vec![
                TrajectoryStep::new("weather", json!({"city": "Beijing"})),
                TrajectoryStep::new("calculator", json!({"expression": "2+3"})),
            ],
            expected: vec![
                ToolExpectation::new("weather").with_argument("city", json!("Beijing")),
                ToolExpectation::new("calculator").with_argument("expression", json!("2+3")),
            ],
            final_answer: "5".to_string(),
            reference_answer: Some("5".to_string()),
        }
    }

    #[test]
    fn perfect_trajectory_passes() {
        let score = TrajectoryEvaluator::new().evaluate(&perfect());
        assert_eq!(score.tool_f1, 1.0);
        assert_eq!(score.argument_accuracy, 1.0);
        assert_eq!(score.step_efficiency, 1.0);
        assert_eq!(score.answer_match, Some(1.0));
        assert!(score.passed);
    }

    #[test]
    fn missing_tool_lowers_recall() {
        let mut trajectory = perfect();
        trajectory.steps.pop();

        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.tool_recall, 0.5);
        assert_eq!(score.tool_precision, 1.0);
        assert!(!score.passed);
    }

    #[test]
    fn wrong_argument_is_counted() {
        let mut trajectory = perfect();
        trajectory.steps[0] = TrajectoryStep::new("weather", json!({"city": "Shanghai"}));

        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.argument_accuracy, 0.5);
        assert!(!score.passed);
    }

    #[test]
    fn extra_steps_reduce_efficiency() {
        let mut trajectory = perfect();
        trajectory.steps.push(TrajectoryStep::new(
            "calculator",
            json!({"expression": "1+1"}),
        ));

        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert!(score.step_efficiency < 1.0);
    }

    #[test]
    fn answer_mismatch_is_visible() {
        let mut trajectory = perfect();
        trajectory.final_answer = "6".to_string();

        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.answer_match, Some(0.0));
    }

    #[test]
    fn a_task_that_needs_no_tools_passes_when_nothing_was_called() {
        let trajectory = Trajectory {
            steps: Vec::new(),
            expected: Vec::new(),
            final_answer: "4".to_string(),
            reference_answer: Some("4".to_string()),
        };
        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.argument_accuracy, 1.0);
        assert!(score.passed);
    }

    #[test]
    fn swapped_identical_tool_calls_keep_full_argument_credit() {
        let mut trajectory = perfect();
        trajectory.steps.swap(0, 1);
        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.argument_accuracy, 1.0);
        assert!(score.passed);
    }

    /// Greedy per-expectation matching can consume the only call that fully
    /// satisfies a later expectation; the assignment must be solved as a group.
    #[test]
    fn matching_considers_the_whole_assignment() {
        let mut trajectory = perfect();
        trajectory.steps = vec![
            TrajectoryStep::new("lookup", json!({"id": 2})),
            TrajectoryStep::new("lookup", json!({"id": 1})),
        ];
        trajectory.expected = vec![
            ToolExpectation::new("lookup"),
            ToolExpectation::new("lookup").with_argument("id", json!(1)),
        ];
        trajectory.reference_answer = None;

        let score = TrajectoryEvaluator::new().evaluate(&trajectory);
        assert_eq!(score.argument_accuracy, 1.0);
        assert!(score.passed);
    }
}
