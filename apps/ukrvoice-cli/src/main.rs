//! UkrVoice CLI — noninteractive, predictable exit codes, structured stderr,
//! machine-readable stdout. See SPEC section 3 (apps/ukrvoice-cli).

use clap::Parser;
use std::fmt;
use std::process::exit;
use tracing::error;

mod commands;

#[derive(Parser, Debug)]
#[command(name = "ukrvoice", about = "UkrVoice — локальний розпізнавач української мови")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Subcommand, Debug)]
enum Commands {
    /// Перевірити інструментарій, диск, моделі (doctor з SPEC M0).
    Doctor,
    /// Список моделей та перевірка контрольних сум.
    Models {
        #[arg(long)]
        verify: bool,
    },
    /// Розпознати файл аудіо/відео.
    Transcribe {
        #[arg(long)]
        input: std::path::PathBuf,
        #[arg(long, default_value = "uk")]
        language: String,
        #[arg(long, default_value = "accuracy")]
        profile: String,
        #[arg(long)]
        output: Option<std::path::PathBuf>,
        #[arg(long, value_delimiter = ',', default_value = "json,srt,txt")]
        format: Vec<String>,
    },
    /// Пакетне розпізнавання з чергою.
    Batch {
        #[arg(long)]
        input_dir: std::path::PathBuf,
        #[arg(long)]
        output: Option<std::path::PathBuf>,
    },
    /// Продовжити за чекпоинтом після збою.
    Resume {
        #[arg(long)]
        job: String,
    },
    /// Експортувати існуючий результат у формати.
    Export {
        #[arg(long)]
        input: std::path::PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "srt,txt")]
        format: Vec<String>,
    },
    /// Замір якості на замерзлому рівні (frozen benchmark).
    Bench {
        #[arg(long)]
        corpus: Option<std::path::PathBuf>,
    },
    /// Валідувати проєкт (фікстури, хеші, маніфести моделей).
    ValidateProject,
}

fn main() {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        error!("{err}");
        exit(err.exit_code());
    }
}

fn run(cli: Cli) -> CliResult<()> {
    match cli.command {
        Commands::Doctor => commands::doctor(),
        Commands::Models { verify } => commands::models(verify),
        Commands::Transcribe {
            input,
            language,
            profile,
            output,
            format,
        } => commands::transcribe(&input, &language, &profile, output.as_deref(), &format),
        Commands::Batch { input_dir, output } => {
            commands::batch(&input_dir, output.as_deref())
        }
        Commands::Resume { job } => commands::resume(&job),
        Commands::Export { input, format } => commands::export(&input, &format),
        Commands::Bench { corpus } => commands::bench(corpus.as_deref()),
        Commands::ValidateProject => commands::validate_project(),
    }
}

type CliResult<T> = Result<T, CliError>;

#[derive(Debug)]
enum CliError {
    Io(String),
    Config(String),
    Asr(String),
    Job(String),
}

impl CliError {
    fn exit_code(&self) -> i32 {
        match self {
            CliError::Config(_) => 2,
            CliError::Io(_) => 1,
            CliError::Asr(_) => 3,
            CliError::Job(_) => 4,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Io(s) => write!(f, "io: {s}"),
            CliError::Config(s) => write!(f, "config: {s}"),
            CliError::Asr(s) => write!(f, "asr: {s}"),
            CliError::Job(s) => write!(f, "job: {s}"),
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        CliError::Io(e.to_string())
    }
}
