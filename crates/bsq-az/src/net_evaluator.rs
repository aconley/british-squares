//! Judges positions with a trained neural net.
//!
//! Microsoft's ONNX Runtime does the calculation, through the crate `ort`. The
//! net is a file that the Python code in `trainer/` wrote; `export.py` there
//! describes what is in it.

use std::path::Path;

use bsq_core::{Square, Topology};
use clap::ValueEnum;
use ort::{
    environment::Environment,
    ep::{self, cuda::ConvAlgorithmSearch},
    session::{Session, SessionOutputs},
    value::TensorRef,
};

use crate::{Evaluator, EvaluatorError, Judgment, NetInput};

/// The probabilities that the net gives for the result: win, draw and loss.
const RESULTS: usize = 3;

/// What runs a net.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Device {
    /// The processor, with all of its cores.
    Cpu,
    /// An NVIDIA graphics card. Needs the version of ONNX Runtime for it, from the
    /// Python package `onnxruntime-gpu`, and NVIDIA's CUDA libraries.
    Cuda,
}

/// Microsoft's ONNX Runtime, loaded and ready to run nets. A process can load it
/// only once, so all of its nets share one.
#[derive(Debug)]
pub struct OnnxRuntime {
    environment: Environment,
}

impl OnnxRuntime {
    /// Loads ONNX Runtime from its shared library. The Python code in `trainer/`
    /// comes with one, and `python -m bsq_trainer.onnx_runtime` prints its path.
    pub fn load(library: &Path) -> Result<Self, EvaluatorError> {
        let environment = ort::init_from(library)
            .map_err(failed)?
            .with_telemetry(false)
            .build()
            .map_err(failed)?;
        Ok(Self { environment })
    }
}

/// A neural net, ready to judge positions.
#[derive(Debug)]
pub struct NetEvaluator {
    session: Session,
    topology: Topology,
}

impl NetEvaluator {
    /// Reads the net in the ONNX file `net`, to run it on `device`. Fails if the
    /// device can't be used.
    ///
    /// On the CPU, each evaluator uses all processor cores for its calculations. That
    /// suits one evaluator with large batches, but several at the same time would get
    /// in each other's way.
    pub fn load(runtime: &OnnxRuntime, net: &Path, device: Device) -> Result<Self, EvaluatorError> {
        let mut builder = Session::builder(&runtime.environment).map_err(failed)?;
        if let Device::Cuda = device {
            let cuda = ep::CUDA::default()
                // By default, it tries out every algorithm whenever the size of the
                // batch changes, which it often does near the end of self-play.
                .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
                .build()
                // By default, it would quietly use the much slower CPU instead.
                .error_on_failure();
            builder = builder.with_execution_providers([cuda]).map_err(failed)?;
        }
        let session = builder.commit_from_file(net).map_err(failed)?;

        let rules = session.metadata().map_err(failed)?.custom("rules");
        let topology = match rules.as_deref() {
            Some("squares") => Topology::Plane,
            Some("donuts") => Topology::Torus,
            other => {
                return Err(EvaluatorError(format!(
                    "{} is a net for {}",
                    net.display(),
                    other.unwrap_or("unknown rules"),
                )));
            }
        };
        Ok(Self { session, topology })
    }

    /// The board of the variant that the net was trained for. Its judgments are
    /// worthless for the other one.
    pub fn topology(&self) -> Topology {
        self.topology
    }
}

impl Evaluator for NetEvaluator {
    fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
        let planes: Vec<_> = inputs.iter().map(NetInput::planes).collect();
        let shape = [inputs.len(), NetInput::PLANES, Square::SIDE, Square::SIDE];
        let planes = TensorRef::from_array_view((shape, planes.as_flattened().as_flattened()))
            .map_err(failed)?;
        let outputs = self
            .session
            .run(ort::inputs!["planes" => planes])
            .map_err(failed)?;
        let policies = read_output::<{ Square::COUNT }>(&outputs, "policy", inputs.len())?;
        let results = read_output::<RESULTS>(&outputs, "result", inputs.len())?;
        Ok(inputs
            .iter()
            .zip(policies)
            .zip(results)
            .map(|((input, logits), [win, _, loss])| Judgment {
                policy: legal_shares(input, logits),
                value: win - loss,
            })
            .collect())
    }
}

/// Reads the output called `name`, which must hold `N` numbers for each position.
///
/// Also checks that they are finite. A net whose training went wrong answers
/// "not a number" to everything, and the tree search would play on with that.
fn read_output<'a, const N: usize>(
    outputs: &'a SessionOutputs,
    name: &str,
    positions: usize,
) -> Result<&'a [[f32; N]], EvaluatorError> {
    let output = outputs
        .get(name)
        .ok_or_else(|| EvaluatorError(format!("the net has no output {name}")))?;
    let (_, numbers) = output.try_extract_tensor::<f32>().map_err(failed)?;
    if numbers.len() != positions * N {
        return Err(EvaluatorError(format!(
            "the net's output {name} has the wrong size"
        )));
    }
    if !numbers.iter().all(|number| number.is_finite()) {
        return Err(EvaluatorError(format!(
            "the net's output {name} is not finite"
        )));
    }
    Ok(numbers.as_chunks().0)
}

/// Turns the net's answers for all squares into shares of the legal placements
/// that add up to 1: a softmax over those alone.
fn legal_shares(input: &NetInput, logits: &[f32; Square::COUNT]) -> [f32; Square::COUNT] {
    // Taking the highest away changes nothing, because only differences count,
    // and it keeps the exponentials from overflowing.
    let highest = input
        .own_open
        .iter()
        .map(|square| logits[square.index()])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut shares = [0.0; Square::COUNT];
    for square in input.own_open {
        shares[square.index()] = (logits[square.index()] - highest).exp();
    }
    let total: f32 = shares.iter().sum();
    shares.map(|share| share / total)
}

fn failed(error: impl std::fmt::Display) -> EvaluatorError {
    EvaluatorError(error.to_string())
}

#[cfg(test)]
mod tests {
    use bsq_core::{Position, Rules};

    use super::*;

    #[test]
    fn shares_are_a_softmax_over_the_legal_placements() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        position.play("a1".parse().unwrap()).unwrap();
        let input = NetInput::new(&position);
        let square = |name: &str| name.parse::<Square>().unwrap().index();
        let mut logits = [-900.0; Square::COUNT];
        // Taken, next to it, and two legal ones, all far too low or high for an
        // exponential.
        logits[square("a1")] = 500.0;
        logits[square("b1")] = 500.0;
        logits[square("d4")] = -200.0;
        logits[square("e5")] = -200.0 - 3_f32.ln();

        let shares = legal_shares(&input, &logits);
        assert_eq!(shares[square("a1")], 0.0);
        assert_eq!(shares[square("b1")], 0.0);
        assert!((shares[square("d4")] - 0.75).abs() < 1e-5, "{shares:?}");
        assert!((shares[square("e5")] - 0.25).abs() < 1e-5, "{shares:?}");
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_missing_library_is_an_error() {
        let error = OnnxRuntime::load(Path::new("no/such/library")).unwrap_err();
        assert!(error.to_string().contains("no/such/library"), "{error}");
    }
}
