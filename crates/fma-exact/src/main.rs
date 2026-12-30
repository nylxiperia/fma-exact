use fma_exact::float::*;
use fma_exact::schedule::*;
use fma_exact::search::*;
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

const HELP: &str = "fma-exact fuzz FORMAT                       stdin: little-endian u16 triples
fma-exact replay FORMAT SHAPE TREE FIRST COUNT COEFFS [SPLIT RIGHT]
fma-exact certify FORMAT SHAPE TREE FIRST COUNT COEFFS MONO NAME WORST SPLIT [CUT]
fma-exact emit-ptx [sm_80|sm_90|sm_120]
fma-exact emit-triton
fma-exact seed|opt|prove FORMAT SHAPE TREE FIRST COUNT COEFFS MS THREADS RADIUS MONO PIN
Formats: bf16 fp16 e4m3 e5m2. Shapes: centered_odd odd_factorized tanh_capped even
x_times_centered_odd exp2_unit general_horner free_offset. Trees: horner estrin.
FIRST and SPLIT are raw positive encodings in decimal. COEFFS are comma-separated
decimal encodings (multiple seed vectors separated by /). Replay outputs u16 pairs
(+u,-u). Seed/opt read f64 target pairs. Prove reads two i32 ord spans per input.
MONO and PIN are 0 or 1. RADIUS 65536 covers all finite encodings.
Append SPLIT (raw encoding) to opt/prove with MONO=1 and six coefficients
for a pair of centered D3 programs or the free_offset variant.
Certify reads prove spans and writes raw FMA1. Use SPLIT=0 for a single piece.
For free_offset include the split partition CUT and all six coefficients.";
fn main() {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("emit-ptx") => {
            return print!(
                "{}",
                fma_exact::codegen::ptx(args.get(2).map_or("sm_80", String::as_str))
            );
        }
        Some("emit-triton") => return print!("{}", fma_exact::codegen::triton()),
        _ => {}
    }
    if args.len() < 3 || args[1] == "--help" {
        println!("{HELP}");
        return;
    }
    let f = match args[2].as_str() {
        "bf16" => BF16,
        "fp16" => FP16,
        "e4m3" => E4M3,
        "e5m2" => E5M2,
        _ => panic!("{HELP}"),
    };
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).unwrap();
    let write = |v: Vec<u8>| io::stdout().lock().write_all(&v).unwrap();
    let op = args[1].as_str();
    if op == "fuzz" {
        assert!(data.len().is_multiple_of(6));
        write(
            data.as_chunks::<6>()
                .0
                .iter()
                .flat_map(|b| {
                    let a = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
                    f.fma_rn(a(0), a(2), a(4)).to_le_bytes()
                })
                .collect(),
        );
        return;
    }
    let num = |i: usize| args[i].parse::<usize>().unwrap();
    let shape = match args[3].as_str() {
        "centered_odd" => Shape::Centered,
        "free_offset" => Shape::Offset,
        "odd_factorized" => Shape::Odd,
        "tanh_capped" => Shape::Tanh,
        "even" => Shape::Even,
        "x_times_centered_odd" => Shape::TimesCentered,
        "exp2_unit" => Shape::Exp2,
        "general_horner" => Shape::General,
        _ => panic!("{HELP}"),
    };
    let tree = match args[4].as_str() {
        "horner" => Tree::Horner,
        "estrin" => Tree::Estrin,
        _ => panic!("{HELP}"),
    };
    let count = num(6);
    assert!(count > 0 && num(5) + count <= f.limit as usize);
    let start = num(5) as u16;
    let s = Schedule {
        f,
        shape,
        tree,
        clamp: start + count as u16 - 1,
    };
    let parse = |v: &str| {
        v.split(',')
            .map(|x| x.parse::<u16>().unwrap())
            .collect::<Vec<_>>()
    };
    let cs: Vec<_> = args[7].split('/').map(parse).collect();
    let c = &cs[0];
    assert!(
        cs.iter()
            .all(|v| v.len() == c.len() && v.iter().all(|&x| f.mag(x) < f.limit))
    );
    if op == "replay" {
        let other = args.get(9).map(|v| parse(v));
        write(
            (start..=s.clamp)
                .flat_map(|u| [u, u | f.sign])
                .flat_map(|x| {
                    match &other {
                        Some(v) => s.lop3(x, num(8) as u16, c, v),
                        None => s.eval(x, c),
                    }
                    .to_le_bytes()
                })
                .collect(),
        );
        return;
    }
    assert!((2..=7).contains(&c.len()) && (tree == Tree::Horner || (3..=5).contains(&c.len())));
    assert_eq!(data.len(), count * 16);
    let mut g = vec![];
    let targets = data
        .as_chunks::<16>()
        .0
        .iter()
        .map(|b| {
            if op == "prove" || op == "certify" {
                let a = |i: usize| i32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                g.push([Span(a(0), a(4)), Span(a(8), a(12))]);
                [0.; 2]
            } else {
                [
                    f64::from_le_bytes(b[..8].try_into().unwrap()),
                    f64::from_le_bytes(b[8..].try_into().unwrap()),
                ]
            }
        })
        .collect();
    if op == "certify" {
        let cut = args.get(12).map(|_| num(12) as u16);
        let stream = fma_exact::cert::export(
            s,
            start,
            &g,
            if cut.is_some() { 3 } else { c.len() },
            num(8) != 0,
            cut,
        );
        let mut out = format!("FMA1 {}\n", args[2..12].join(" ")).into_bytes();
        out.extend(stream);
        write(out);
        return;
    }
    let p = Problem {
        s,
        start,
        ord_start: None,
        targets,
        mono: num(11) != 0,
        fixed_first: num(12) != 0,
        split: args.get(13).map(|_| num(13) - num(5)),
    };
    if let Some(j) = p.split {
        assert!(j > 0 && j < count && p.mono && c.len() == 6 && op != "seed")
    }
    assert!(!p.mono || matches!(shape, Shape::Centered | Shape::Offset | Shape::General));
    assert!(p.split.is_none() || shape != Shape::General);
    let end = Instant::now() + Duration::from_millis(num(8) as u64);
    let threads = num(9);
    assert!(threads > 0);
    let r = num(10) as i32;
    assert!((0..=65536).contains(&r));
    let (out, nodes) = match op {
        "seed" => (Outcome::Sat(p.seed(&cs, end)), 0),
        "opt" => {
            let (a, done, n) = p.optimize(c, r, threads, end);
            let tag = if done {
                if a.is_empty() { "UNSAT" } else { "DONE" }
            } else {
                "TIMEOUT"
            };
            println!("{tag} {n} {a:?}");
            return;
        }
        "prove" => p.prove(c, r, threads, end, &g),
        _ => panic!("{HELP}"),
    };
    match out {
        Outcome::Sat(a) => println!("SAT {nodes} {a:?}"),
        Outcome::Unsat => println!("UNSAT {nodes} []"),
        Outcome::Timeout => println!("TIMEOUT {nodes} []"),
    }
}
