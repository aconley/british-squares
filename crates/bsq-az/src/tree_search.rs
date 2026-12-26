//! Monte Carlo tree search, guided by an [`Evaluator`].
//!
//! Alpha-beta looks at every reply that could matter, up to some depth. This
//! search instead grows a tree one position at a time, and spends most of its
//! effort on the moves that look best so far. It repeats one step, called a
//! simulation:
//!
//! 1. **Select.** Walk down from the root, choosing a move at each position, until
//!    reaching a position that is new to the tree.
//! 2. **Evaluate.** Ask the evaluator how good that position is, and how promising
//!    each move from there looks. If the game is over, use its result instead.
//! 3. **Back up.** Go back along the path to the root, and add the value to the
//!    average of every move on it.
//!
//! The move to walk down is the one with the highest sum of two numbers:
//!
//! ```text
//! average value so far  +  C * prior * sqrt(parent's visits) / (1 + own visits)
//! ```
//!
//! The first rewards moves that have done well. The second rewards moves that the
//! evaluator finds promising (the prior) and that were tried rarely, and it
//! shrinks with every visit. For example, take C = 1.5 and a position visited 100
//! times. A move with prior 0.2 that averaged 0.3 over 59 visits gets
//! 0.3 + 1.5 * 0.2 * 10 / 60 = 0.35. One with the same prior that averaged 0.1
//! over 9 visits gets 0.1 + 1.5 * 0.2 * 10 / 10 = 0.4, so it is tried next, to find
//! out whether it is really worse. A move that was never tried has no average yet,
//! and counts as a draw. This rule is known as PUCT.
//!
//! In the end we play the most visited move. With enough simulations, a move keeps
//! getting visits only if it stays good while it is looked at closely.

use std::num::NonZeroU32;

use bsq_core::{Move, Outcome, Position, Square};
use rand::Rng;
use rand_distr::{Distribution, Exp1};

use crate::{Evaluator, EvaluatorError, Judgment, NetInput};

/// How much the search explores moves that it has tried rarely: `C` in the
/// module documentation.
const EXPLORATION: f32 = 1.5;

/// How much of the priors at the root is replaced by random numbers in self-play.
const ROOT_NOISE: f32 = 0.25;

/// What a tree search found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeSearchResult {
    /// The move that was visited most, or `None` if the game is over.
    pub best_move: Option<Move>,
    /// The share of the simulations that went to each placement, in the order of
    /// [`Square::index`]. All zero if there is no legal placement.
    pub policy: [f32; Square::COUNT],
    /// How the player to move can expect the game to end, from -1 for a sure loss
    /// to 1 for a sure win: the average over all simulations.
    pub value: f32,
}

/// Searches `position` with this many simulations, after judging `position`
/// itself. The same evaluator answers always give the same result. Fails if the
/// evaluator does.
pub fn search_tree(
    position: &Position,
    evaluator: &mut impl Evaluator,
    simulations: NonZeroU32,
) -> Result<TreeSearchResult, EvaluatorError> {
    let results = search_trees(std::slice::from_ref(position), evaluator, simulations)?;
    Ok(results[0])
}

/// Searches each of `positions` like [`search_tree`], and returns the results in the
/// same order. The searches run side by side and share batches for the evaluator,
/// which is much faster with a net than one after the other.
pub fn search_trees(
    positions: &[Position],
    evaluator: &mut impl Evaluator,
    simulations: NonZeroU32,
) -> Result<Vec<TreeSearchResult>, EvaluatorError> {
    let mut trees: Vec<Tree> = positions.iter().copied().map(Tree::new).collect();
    for _ in 0..=simulations.get() {
        // The trees whose simulation ends in a finished game need nothing more.
        let (waiting, leaves): (Vec<&mut Tree>, Vec<Leaf>) = trees
            .iter_mut()
            .filter_map(|tree| tree.find_leaf().map(|leaf| (tree, leaf)))
            .unzip();
        if leaves.is_empty() {
            continue;
        }
        let judgments = judge(&leaves, evaluator)?;
        for ((tree, leaf), judgment) in waiting.into_iter().zip(leaves).zip(&judgments) {
            tree.expand(leaf, judgment);
        }
    }
    Ok(trees.iter().map(Tree::result).collect())
}

/// Lets `evaluator` judge the positions of `leaves`, all at once and in the same order.
pub(crate) fn judge(
    leaves: &[Leaf],
    evaluator: &mut impl Evaluator,
) -> Result<Vec<Judgment>, EvaluatorError> {
    let inputs: Vec<NetInput> = leaves
        .iter()
        .map(|leaf| NetInput::new(&leaf.position))
        .collect();
    evaluator.evaluate(&inputs)
}

/// A move in the tree, and the position after it. The root stands for the
/// position that the search started from, and its move is never looked at.
struct Node {
    mv: Move,
    /// How promising the evaluator found the move, compared with its siblings.
    prior: f32,
    /// How many simulations went through this node.
    visits: u32,
    /// The sum of the values that those simulations found, for the player who
    /// made the move.
    total_value: f32,
    /// The index of the first move from here. The others follow it.
    first_child: usize,
    /// How many moves from here are in the tree: none until the position has been
    /// evaluated, then all of them.
    child_count: usize,
}

impl Node {
    fn new(mv: Move, prior: f32) -> Self {
        Self {
            mv,
            prior,
            visits: 0,
            total_value: 0.0,
            first_child: 0,
            child_count: 0,
        }
    }

    /// The average value for the player who made the move, or 0 (a draw) before
    /// the first visit.
    fn average_value(&self) -> f32 {
        self.total_value / self.visits.max(1) as f32
    }
}

/// A position that is new to the tree and has to be evaluated.
pub(crate) struct Leaf {
    pub(crate) position: Position,
    /// The nodes from the root to this position, both included.
    path: Vec<usize>,
}

impl Leaf {
    /// Whether this is the position that the search started from.
    pub(crate) fn is_root(&self) -> bool {
        self.path.len() == 1
    }
}

pub(crate) struct Tree {
    root_position: Position,
    /// All nodes, starting with the root. The children of a node are next to each
    /// other.
    nodes: Vec<Node>,
}

const ROOT: usize = 0;

impl Tree {
    pub(crate) fn new(root_position: Position) -> Self {
        Self {
            root_position,
            nodes: vec![Node::new(Move::Pass, 1.0)],
        }
    }

    /// Walks from the root to a position that needs an evaluation, and returns
    /// it. If the walk ends in a finished game instead, backs up its result, which
    /// completes the simulation, and returns `None`.
    pub(crate) fn find_leaf(&mut self) -> Option<Leaf> {
        let mut position = self.root_position;
        let mut path = vec![ROOT];
        let mut node = ROOT;
        loop {
            if let Some(outcome) = position.outcome() {
                let last_to_move = position.to_move().other();
                let value = match outcome {
                    Outcome::Draw => 0.0,
                    Outcome::Win(side) if side == last_to_move => 1.0,
                    Outcome::Win(_) => -1.0,
                };
                self.back_up(&path, value);
                return None;
            }
            if self.nodes[node].child_count == 0 {
                if !position.legal_placements().is_empty() {
                    return Some(Leaf { position, path });
                }
                // The player has to pass. There is nothing to judge, so the walk
                // goes on behind the pass.
                self.add_children(node, [(Move::Pass, 1.0)]);
            }
            node = self.most_promising_child(node);
            position.play_unchecked(self.nodes[node].mv);
            path.push(node);
        }
    }

    /// Adds the moves from `leaf` to the tree, and completes the simulation.
    pub(crate) fn expand(&mut self, leaf: Leaf, judgment: &Judgment) {
        let node = leaf.path[leaf.path.len() - 1];
        let placements = leaf.position.legal_placements();
        self.add_children(
            node,
            placements
                .iter()
                .map(|square| (Move::Place(square), judgment.policy[square.index()])),
        );
        // The judgment is for the player to move, and a node's value is for the
        // player who moved there.
        self.back_up(&leaf.path, -judgment.value);
    }

    /// Mixes random numbers into the priors of the moves at the root, which must
    /// have been expanded.
    pub(crate) fn add_noise_to_root(&mut self, rng: &mut impl Rng) {
        // The random numbers have to add up to 1, like the priors. Drawing them from
        // an exponential distribution and dividing by their sum makes all such
        // numbers equally likely, and usually favors a few moves clearly. This is a
        // Dirichlet distribution with parameter 1.
        let root = &self.nodes[ROOT];
        let children = root.first_child..root.first_child + root.child_count;
        let noise: Vec<f32> = Exp1.sample_iter(rng).take(root.child_count).collect();
        let total: f32 = noise.iter().sum();
        for (node, noise) in self.nodes[children].iter_mut().zip(noise) {
            node.prior = (1.0 - ROOT_NOISE) * node.prior + ROOT_NOISE * noise / total;
        }
    }

    /// Adds moves with their priors as the children of `parent`.
    fn add_children(&mut self, parent: usize, moves: impl IntoIterator<Item = (Move, f32)>) {
        let first_child = self.nodes.len();
        let children = moves.into_iter().map(|(mv, prior)| Node::new(mv, prior));
        self.nodes.extend(children);
        self.nodes[parent].first_child = first_child;
        self.nodes[parent].child_count = self.nodes.len() - first_child;
    }

    /// The child that the next simulation should visit, by the rule in the module
    /// documentation. `parent` must have children.
    fn most_promising_child(&self, parent: usize) -> usize {
        let node = &self.nodes[parent];
        let exploration = EXPLORATION * (node.visits as f32).sqrt();
        let promise = |child: &Node| {
            child.average_value() + exploration * child.prior / (1 + child.visits) as f32
        };
        let mut best = node.first_child;
        let mut best_promise = f32::NEG_INFINITY;
        for (index, child) in self.children(parent) {
            let promise = promise(child);
            if promise > best_promise {
                best = index;
                best_promise = promise;
            }
        }
        best
    }

    fn children(&self, parent: usize) -> impl Iterator<Item = (usize, &Node)> {
        let node = &self.nodes[parent];
        let range = node.first_child..node.first_child + node.child_count;
        range.clone().zip(&self.nodes[range])
    }

    /// Counts a simulation at every node of `path`. `value` is for the player who
    /// made the last move of the path.
    fn back_up(&mut self, path: &[usize], value: f32) {
        let mut value = value;
        for &node in path.iter().rev() {
            self.nodes[node].visits += 1;
            self.nodes[node].total_value += value;
            // The move before was made by the other player.
            value = -value;
        }
    }

    pub(crate) fn result(&self) -> TreeSearchResult {
        let mut policy = [0.0; Square::COUNT];
        let mut best: Option<&Node> = None;
        // The first simulation judged the root, and each later one went on to one
        // of its children.
        let visits_to_children = (self.nodes[ROOT].visits - 1) as f32;
        for (_, child) in self.children(ROOT) {
            if best.is_none_or(|best| child.visits > best.visits) {
                best = Some(child);
            }
            if let Move::Place(square) = child.mv {
                policy[square.index()] = child.visits as f32 / visits_to_children;
            }
        }
        TreeSearchResult {
            best_move: best.map(|node| node.mv),
            policy,
            value: -self.nodes[ROOT].average_value(),
        }
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::{Bitboard, Rules, Side, Topology};
    use bsq_oracle::Solution;
    use proptest::prelude::*;
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::evaluator::{JudgeWith, uniform_judgment};

    fn simulations(count: u32) -> NonZeroU32 {
        NonZeroU32::new(count).unwrap()
    }

    fn after(rules: Rules, moves: &str) -> Position {
        let mut position = Position::new(rules);
        for mv in moves.split_whitespace() {
            position.play(mv.parse().unwrap()).unwrap();
        }
        position
    }

    fn square(name: &str) -> Square {
        name.parse().unwrap()
    }

    /// Finds every placement equally promising, and is sure that whoever has a
    /// piece on `prize` wins.
    fn wants_square(prize: Square) -> impl Evaluator {
        JudgeWith(move |input: &NetInput| {
            let has = |pieces: Bitboard| f32::from(u8::from(pieces.contains(prize)));
            Judgment {
                value: has(input.own_pieces) - has(input.opponent_pieces),
                ..uniform_judgment(input)
            }
        })
    }

    #[test]
    fn values_count_for_the_right_player() {
        // The search has to see that placing on the prize is good for the player
        // who does it, whichever player that is, and that the other then has it
        // against them.
        for moves in ["", "a1"] {
            let mut evaluator = wants_square(square("d4"));
            let position = after(Rules::BRITISH_SQUARES, moves);
            let result = search_tree(&position, &mut evaluator, simulations(500)).unwrap();
            assert_eq!(result.best_move, Some(Move::Place(square("d4"))));
            assert!(result.value > 0.5, "{result:?}");
        }
        let mut evaluator = wants_square(square("d4"));
        let taken = after(Rules::BRITISH_SQUARES, "d4");
        let result = search_tree(&taken, &mut evaluator, simulations(50)).unwrap();
        assert_eq!(result.value, -1.0);
    }

    /// Expects draws, and is sure that `favorite` is the best placement if it is
    /// legal.
    fn prefers(favorite: Square) -> impl Evaluator {
        JudgeWith(move |input: &NetInput| {
            if !input.own_open.contains(favorite) {
                return uniform_judgment(input);
            }
            let mut policy = [0.0; Square::COUNT];
            policy[favorite.index()] = 1.0;
            Judgment { policy, value: 0.0 }
        })
    }

    #[test]
    fn promising_moves_get_the_most_simulations() {
        let favorite = square("b4");
        let position = Position::new(Rules::BRITISH_DONUTS);
        let result = search_tree(&position, &mut prefers(favorite), simulations(40)).unwrap();
        assert_eq!(result.best_move, Some(Move::Place(favorite)));
        assert!(result.policy[favorite.index()] > 0.9, "{result:?}");
    }

    #[test]
    fn a_player_who_must_pass_passes_without_being_judged() {
        let mut strict = JudgeWith(|input: &NetInput| {
            assert!(!input.own_open.is_empty());
            uniform_judgment(input)
        });
        let position = after(Rules::BRITISH_SQUARES, "e2 c5 e4 d1 c2 a3 b4 d3 a5 d5 a1");
        let result = search_tree(&position, &mut strict, simulations(100)).unwrap();
        assert_eq!(result.best_move, Some(Move::Pass));
        assert_eq!(result.policy, [0.0; Square::COUNT]);
    }

    #[test]
    fn a_finished_game_has_no_move_and_its_result_as_value() {
        // X ends with three more pieces than O, and it would be O's turn.
        for (komi, value_for_o) in [(2, -1.0), (3, 0.0), (4, 1.0)] {
            let rules = Rules {
                komi,
                ..Rules::BRITISH_SQUARES
            };
            let end = after(rules, "e2 c5 e4 d1 c2 a3 b4 d3 a5 d5 a1 pass b1 pass b2");
            let result =
                search_tree(&end, &mut JudgeWith(uniform_judgment), simulations(10)).unwrap();
            assert_eq!(result.best_move, None);
            assert_eq!(result.value, value_for_o);
        }
    }

    #[test]
    fn a_quarter_of_every_prior_is_noise() {
        let position = Position::new(Rules::BRITISH_SQUARES);
        let mut tree = Tree::new(position);
        let leaf = tree.find_leaf().unwrap();
        assert!(leaf.is_root());
        let input = NetInput::new(&position);
        tree.expand(leaf, &uniform_judgment(&input));
        tree.add_noise_to_root(&mut StdRng::seed_from_u64(0));

        let priors: Vec<f32> = tree.children(ROOT).map(|(_, node)| node.prior).collect();
        assert_eq!(priors.len(), 24);
        assert!((priors.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(priors.iter().all(|&prior| prior >= 0.75 / 24.0));
        assert!(priors.iter().any(|&prior| prior > 1.5 / 24.0), "{priors:?}");
    }

    #[test]
    fn searching_side_by_side_changes_nothing() {
        let positions = [
            after(Rules::BRITISH_SQUARES, "a1 c3 b1"),
            after(Rules::BRITISH_DONUTS, "a1 c3"),
            finished(),
            after(Rules::BRITISH_SQUARES, ""),
        ];
        let mut evaluator = wants_square(square("d4"));
        let together = search_trees(&positions, &mut evaluator, simulations(200)).unwrap();
        for (position, result) in positions.iter().zip(together) {
            let alone = search_tree(position, &mut evaluator, simulations(200)).unwrap();
            assert_eq!(result, alone);
        }
    }

    /// A game played to its end with the first legal move every time.
    fn finished() -> Position {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        while !position.is_over() {
            let first = position.legal_placements().iter().next();
            position.play_unchecked(first.map_or(Move::Pass, Move::Place));
        }
        position
    }

    #[test]
    fn a_failing_evaluator_stops_the_search() {
        struct Broken;
        impl Evaluator for Broken {
            fn evaluate(&mut self, _: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
                Err(EvaluatorError("broken".to_owned()))
            }
        }
        let position = Position::new(Rules::BRITISH_SQUARES);
        let result = search_tree(&position, &mut Broken, simulations(10));
        assert_eq!(result, Err(EvaluatorError("broken".to_owned())));
    }

    /// Positions of British Donuts in which at most five squares are still open
    /// to anyone, and the player to move has a choice.
    fn late_positions() -> impl Strategy<Value = Position> {
        prop::collection::vec(any::<prop::sample::Index>(), Square::COUNT).prop_filter_map(
            "no choice left",
            |picks| {
                let mut position = Position::new(Rules::BRITISH_DONUTS);
                for pick in picks {
                    let open =
                        position.open_squares(Side::First) | position.open_squares(Side::Second);
                    let placements: Vec<Square> = position.legal_placements().iter().collect();
                    if open.count() <= 5 {
                        return (placements.len() > 1).then_some(position);
                    }
                    let mv = match placements.len() {
                        0 => Move::Pass,
                        _ => Move::Place(*pick.get(&placements)),
                    };
                    position.play(mv).unwrap();
                }
                None
            },
        )
    }

    proptest! {
        #[test]
        fn late_in_the_game_it_keeps_the_best_result(position in late_positions()) {
            // Even an evaluator that knows nothing is enough here, because the
            // search reaches the end of the game.
            let result = search_tree(&position, &mut JudgeWith(uniform_judgment), simulations(2000)).unwrap();
            let result_of = |position: &Position| {
                let margin = Solution::shared(Topology::Torus)
                    .margin_before_komi(position);
                (margin - position.rules().komi).signum()
            };
            let mut after = position;
            after.play(result.best_move.unwrap()).unwrap();
            prop_assert_eq!(result_of(&after), result_of(&position));
        }

        #[test]
        fn the_policy_is_a_share_for_each_legal_placement(
            position in late_positions(),
            count in 1_u32..200,
        ) {
            let policy = search_tree(&position, &mut JudgeWith(uniform_judgment), simulations(count)).unwrap().policy;
            prop_assert!((policy.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            for square in Square::all() {
                if !position.legal_placements().contains(square) {
                    prop_assert_eq!(policy[square.index()], 0.0);
                }
            }
        }
    }
}
