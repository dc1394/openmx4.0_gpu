// SPDX-License-Identifier: GPL-3.0-or-later
#include "runner.hpp"
#include "resultfiles.hpp"
#include "session.hpp"
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QJsonObject>
#include <cmath>
#include <limits>
#ifdef Q_OS_WIN
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
// clang-format off
#include <windows.h>
#include <tlhelp32.h>
// clang-format on
#endif

using namespace openmx::desktop;
namespace {
void fail(const QString &text) { throw std::runtime_error(text.toStdString()); }
void save(const QString &path, const QByteArray &data) {
  QSaveFile f(path);
  if (!f.open(QIODevice::WriteOnly) || f.write(data) != data.size() ||
      !f.commit())
    fail(QString::fromUtf8("ファイルを保存できません: ") + path);
}
} // namespace
QString confirmedCudaText(const QString &devices) {
  return QStringLiteral("GPU対角化 有効（gpusolver / %1、GPU ID %2）")
      .arg(devices.contains(',') ? QStringLiteral("cuSOLVERMg") : QStringLiteral("cuSOLVERDn"), devices);
}
Runner::Runner(QObject *parent)
    : QObject(parent), process_(this), log_(this), previewTimer_(this), trajectoryTimer_(this) {
  previewTimer_.setInterval(120);
  trajectoryTimer_.setInterval(800);
  connect(&previewTimer_, &QTimer::timeout, this, [this]{
    readRankLogs(false);
    flushPreview();
  });
  connect(&trajectoryTimer_, &QTimer::timeout, this, [this]{ pollTrajectory(); });
  process_.setProcessChannelMode(QProcess::MergedChannels);
#ifdef Q_OS_WIN
  process_.setCreateProcessArgumentsModifier(
      [](QProcess::CreateProcessArguments *args) {
        args->flags |= CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS;
      });
#endif
  connect(&process_, &QProcess::readyReadStandardOutput, this,
          [this] { consume(); });
  connect(&process_, &QProcess::started, this, [this] {
#ifdef Q_OS_WIN
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    HANDLE child = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE |
                                   PROCESS_QUERY_LIMITED_INFORMATION,
                               FALSE, DWORD(process_.processId()));
    if (!job || !child ||
        !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info,
                                 sizeof(info)) ||
        !AssignProcessToJobObject(job, child)) {
      if (child)
        CloseHandle(child);
      if (job)
        CloseHandle(job);
      stopped_ = true;
      if (output)
        output(QString::fromUtf8(
            "プロセス群の管理に失敗したため、計算を開始しませんでした。\n"));
      process_.kill();
      return;
    }
    CloseHandle(child);
    windowsJob_ = job;
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    bool resumed = false;
    if (snapshot != INVALID_HANDLE_VALUE) {
      if (Thread32First(snapshot, &entry))
        do {
          if (entry.th32OwnerProcessID == DWORD(process_.processId())) {
            HANDLE thread =
                OpenThread(THREAD_SUSPEND_RESUME, FALSE, entry.th32ThreadID);
            if (thread) {
              if (ResumeThread(thread) != DWORD(-1))
                resumed = true;
              CloseHandle(thread);
            }
          }
        } while (Thread32Next(snapshot, &entry));
      CloseHandle(snapshot);
    }
    if (!resumed) {
      stopped_ = true;
      TerminateJobObject(job, 1);
      if (output)
        output(QString::fromUtf8("計算プロセスの開始に失敗しました。\n"));
    }
#endif
  });
  connect(&process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
          this, [this](int code, QProcess::ExitStatus status) {
            consume(true);
            previewTimer_.stop();
            trajectoryTimer_.stop();
            readRankLogs(true);
            flushPreview();
            pollTrajectory();
            log_.close();
#ifdef Q_OS_WIN
            if (windowsJob_) {
              CloseHandle(static_cast<HANDLE>(windowsJob_));
              windowsJob_ = nullptr;
            }
#endif
            const int exitCode = status == QProcess::NormalExit ? code : -1;
            finish(exitCode, stopped_);
          });
  connect(&process_, &QProcess::errorOccurred, this,
          [this](QProcess::ProcessError error) {
            if (output)
              output(process_.errorString() + "\n");
            if (error == QProcess::FailedToStart) {
              previewTimer_.stop();
              trajectoryTimer_.stop();
              flushPreview();
              log_.close();
              finish(-1, false);
            }
          });
}
BundledRuntime::BundledRuntime() : root_(QCoreApplication::applicationDirPath()) { reloadManifest(); }
void BundledRuntime::reloadManifest() {
  manifest_={};
  QString name=root_+"/runtime/manifest.json";
  // Only the command-line integration test can read a provisional receipt.
  // Normal desktop sessions always use the atomically published manifest.
  if (QCoreApplication::arguments().value(1)=="--verify-calculation") {
    const auto test=qEnvironmentVariable("OPENMX_TEST_RUNTIME_MANIFEST");
    const auto canonical=QFileInfo(test).canonicalFilePath();
    const auto area=QFileInfo(root_+"/runtime/gpu-checks").canonicalFilePath();
    if (!test.isEmpty() && !area.isEmpty() && canonical.startsWith(area+"/",Qt::CaseInsensitive))
      name=canonical;
  }
  QFile f(name);
  if (f.open(QIODevice::ReadOnly)) {
    QJsonParseError error;
    const auto json = QJsonDocument::fromJson(f.readAll(), &error);
    if (error.error == QJsonParseError::NoError && json.isObject())
      manifest_ = json.object();
  }
}
Runner::~Runner() {
  output = {};
  finished = {};
  stop();
  process_.waitForFinished(3000);
}
bool Runner::running() const {
  return process_.state() != QProcess::NotRunning;
}
QString BundledRuntime::verifiedFile(const QJsonObject &item) const {
  const auto relative = item.value("path").toString();
  if (relative.isEmpty() || QDir::isAbsolutePath(relative))
    fail(QString::fromUtf8("実行ファイルの同梱情報が不正です。"));
  const auto root = QFileInfo(root_).canonicalFilePath(),
             path = QFileInfo(root_ + "/" + relative).canonicalFilePath();
  if (root.isEmpty() || path.isEmpty() ||
      !path.startsWith(root + "/", Qt::CaseInsensitive))
    fail(QString::fromUtf8("同梱ファイルがありません: ") + relative);
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly))
    fail(QString::fromUtf8("同梱ファイルを開けません: ") + relative);
  const auto head = f.read(64);
  if (head.size() < 64 || !head.startsWith("MZ"))
    fail(QString::fromUtf8("Windows用の実行ファイルではありません: ") +
         relative);
  f.seek(0);
  QCryptographicHash hash(QCryptographicHash::Sha256);
  if (!hash.addData(&f))
    fail(QString::fromUtf8("同梱ファイルを検査できません。"));
  const auto expected = item.value("sha256").toString().toLatin1();
  if (expected.size() != 64 || hash.result().toHex() != expected)
    fail(QString::fromUtf8("同梱ファイルの検査に失敗しました: ") + relative);
  return path;
}
QString BundledRuntime::runtimeProblem(bool cuda, int ranks, const Document *doc, int gpuCount) const {
  if (manifest_.value("format").toInt() != 2 || manifest_.value("validation").toString() != "passed")
    return QString::fromUtf8("この配布物には検証済みのWindows計算本体がありません。");
  const auto engine = manifest_.value(cuda ? "cuda" : "cpu").toObject();
  if (engine.isEmpty())
    return cuda ? QStringLiteral("CPU専用ZIPです。GPUを使うにはCPU＋NVIDIA版ZIPを展開してください。")
                : QString::fromUtf8("CPUエンジンが同梱されていません。");
  QStringList required;
  if (ranks > 1) required << "mpi";
  if (cuda && (gpuCount < 1 || gpuCount > 32))
    return QStringLiteral("GPUの指定台数は1～32です。");
  if (cuda && gpuCount > 1) required << "multi-gpu";
  if (doc) {
    const auto val = [doc](const char *key, const char *fallback) {
      return QString::fromStdString(lower(doc->value(key, fallback)));
    };
    const auto enabled = [&](const char *key) {
      const auto v = val(key, "off");
      return v == "on" || v == "yes" || v == "true" || v == "1";
    };
    const auto solver = lower(doc->value("scf.eigen.lib", default_eigen_library(cuda)));
    if (!supported_eigen_library(cuda, solver))
      return QStringLiteral("選択した計算本体では対角化 %1 を実行できません。%2 を選んでください。")
          .arg(QString::fromStdString(solver), QString::fromLatin1(default_eigen_library(cuda)));
    const auto requested = QString::fromStdString(solver);
    if (engine.value("eigensolver").toString() != requested && !engine.value("eigensolvers").toArray().contains(requested))
      return QStringLiteral("同梱の実行ファイルは %1 に対応していません。この版のZIPを一式展開してください。").arg(requested);
    required << "md:" + val("MD.Type","nomd")
             << "solver:" + val("scf.EigenvalueSolver","cluster")
             << "spin:" + val("scf.SpinPolarization","off")
             << "xc:" + val("scf.XcType","gga-pbe");
    if (enabled("scf.SpinOrbit.Coupling")) required << "soc";
    if (enabled("scf.Hubbard.U")) required << "dft-u";
    if (enabled("Band.dispersion")) required << "bands";
    if (enabled("Dos.fileout") || enabled("DosGauss.fileout")) required << "dos";
    if (enabled("FermiSurfer.fileout")) required << "fermi";
    if (enabled("MO.fileout")) required << "mo";
  }
  const auto features = engine.value("features").toArray();
  for (const auto &feature : required)
    if (!features.contains(feature))
      return QString::fromUtf8("この計算本体で未検証の設定: ") + feature;
  // SHA-256 is checked at launch, not on every keystroke in the GUI.
  return {};
}
void Runner::start(const Document &original, const RunOptions &options) {
  if (running())
    fail(QString::fromUtf8("計算は実行中です。"));
  const auto error = runtimeProblem(options.cuda, options.ranks, &original, options.devices.count(',') + 1);
  if (!error.isEmpty())
    fail(error);
  const auto problems = original.problems();
  if (!problems.empty())
    throw std::runtime_error(problems.front());
  if (options.ranks < 1 || options.threads < 1)
    fail(QString::fromUtf8("MPIとOpenMPの並列数は1以上にしてください。"));
  if (options.outputRoot.trimmed().isEmpty())
    fail(QString::fromUtf8("計算結果の保存先がありません。"));
  const auto engineInfo = manifest_.value(options.cuda ? "cuda" : "cpu").toObject();
  const auto engine = verifiedFile(engineInfo);
  const auto launcher = options.ranks > 1 ? verifiedFile(manifest_.value("mpi").toObject()) : QString();
  if (options.cuda && !QRegularExpression("^[0-9]+(,[0-9]+)*$").match(options.devices).hasMatch())
    fail(QString::fromUtf8("GPU番号は 0 または 0,1 の形式で指定してください。"));
  if (options.cuda) {
    QSet<int> selected;
    for (const auto &token : options.devices.split(',')) {
      bool ok = false;
      const auto ordinal = token.toInt(&ok);
      if (!ok || selected.contains(ordinal)) fail(QStringLiteral("GPU番号は重複しない整数を指定してください。"));
      selected.insert(ordinal);
    }
  }
  Document run = original;
  // Match the visible editor defaults when an imported file omits these
  // keys. The legacy parser's first solver is the obsolete Recursion.
  if (run.value("scf.EigenvalueSolver").empty()) run.set("scf.EigenvalueSolver", "Cluster");
  if (run.value("scf.XcType").empty()) run.set_functional("GGA-PBE");
  mode_ = QString::fromStdString(lower(run.value("MD.Type", "nomd")));
  forceCriterion_ = number(run.value("MD.Opt.criterion", "0.0003"));
  plannedSteps_ = mode_ == "nomd" ? 1 : QString::fromStdString(run.value("MD.maxIter", "1")).toInt();
  if (plannedSteps_ < 1) fail(QString::fromUtf8("最大ステップ数には正の整数を指定してください。"));
  normalBanner_ = false;
  resetCudaOutput(options.cuda, options.devices);
  pendingPreview_.clear();
  previewSkipped_ = false;
  trajectory_.reset();
  resultMessage_.clear();
  const auto structure = run.structure();
  reference_ = structure;
  systemName_ = QString::fromStdString(run.value("System.Name", "openmx"));
  systemName_.replace(QRegularExpression("[^A-Za-z0-9_-]"), "_");
  if (systemName_.isEmpty())
    systemName_ = "openmx";
  destination_ = QDir(options.outputRoot).absolutePath();
  work_ = std::make_unique<QTemporaryDir>(QDir(destination_).filePath(".openmx-run-XXXXXX"));
  if (!work_->isValid()) fail(QStringLiteral("計算用の一時フォルダーを作成できません。"));
  directory_ = work_->path();
  processPartial_.clear();
  rankLogs_.clear();
  rankReadError_.clear();
  if (options.ranks > 1) {
    const QDir logs(work_->filePath(".openmx-console"));
    if (!logs.mkpath("."))
      fail(QStringLiteral("MPIランクのログフォルダーを作成できません。"));
    // Drain the host's stdout last in a poll, so its summary follows workers'
    // output from the same interval. Order within each stream is preserved.
    for (int rank = options.ranks - 1; rank >= 0; --rank)
      for (const auto *suffix : {".err", ".out"})
        rankLogs_.push_back(std::make_unique<RankLog>(logs.filePath(QString::number(rank) + suffix)));
  }
  if (!QDir().mkpath(directory_ + "/data/PAO") ||
      !QDir().mkpath(directory_ + "/data/VPS"))
    fail(QString::fromUtf8("計算フォルダーを作成できません。"));
  // Stage only the selected datasets under ASCII relative names. OpenMX's C
  // keyword reader does not parse quoted paths containing spaces.
  for (const auto &species : structure.species) {
    const auto basis = QString::fromStdString(species.basis).section('-', 0, 0),
               potential = QString::fromStdString(species.potential);
    const QRegularExpression safe("^[A-Za-z0-9_.+-]+$");
    if (!safe.match(basis).hasMatch() || !safe.match(potential).hasMatch())
      fail(QString::fromUtf8("PAO/VPS名が不正です。"));
    for (const auto &relative :
         {"PAO/" + basis + ".pao", "VPS/" + potential + ".vps"}) {
      const auto source = root_ + "/runtime/DFT_DATA19/" + relative,
                 target = directory_ + "/data/" + relative;
      if (!QFileInfo::exists(target) && !QFile::copy(source, target))
        fail(QString::fromUtf8("同梱データを準備できません: ") + relative);
    }
  }
  prefixFrames_ = 0;
  restartFound_ = restartRejected_ = false;
  resumeFrom_ = options.resumeFrom;
  if (!resumeFrom_.isEmpty()) {
    const auto saved = readCalculation(resumeFrom_);
    if (saved.id != options.sessionId || saved.system != systemName_)
      fail(QStringLiteral("保存先の計算が更新されています。結果フォルダーを開き直してください。"));
    prefixFrames_ = prepareContinuation(saved, run, directory_);
  } else {
    const auto restart = lower(run.value("scf.restart","off"));
    if (restart!="off" && restart!="no" && restart!="0" && restart!="false" && restart!="none")
      fail(QStringLiteral("再開するには結果フォルダーを開き、「続きから計算」を選んでください。"));
  }
  run.set("System.Name", systemName_.toStdString());
  run.set("System.CurrentDirectory", "./");
  run.set("System.CurrrentDirectory", "./");
  run.set("DATA.PATH", "data");
  const auto stdoutLevel = run.stdout_level();
  if (run.value("level.of.stdout").empty()) run.set("level.of.stdout", std::to_string(stdoutLevel));
  const auto solver = lower(original.value("scf.eigen.lib", default_eigen_library(options.cuda)));
  run.set("scf.eigen.lib", solver);
  save(directory_ + "/source.dat", QByteArray::fromStdString(original.text()));
  save(directory_ + "/input.dat", QByteArray::fromStdString(run.text()));
  QJsonObject meta{
      {"system", systemName_},
      {"createdUtc",
       QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
      {"backend", options.cuda ? "CUDA" : "CPU"},
      {"eigensolver", QString::fromStdString(solver)},
      {"stdoutLevel", stdoutLevel},
      {"ranks", options.ranks},
      {"threads", options.threads},
      {"devices", options.devices},
      {"inputSha256",
       QString::fromLatin1(
           QCryptographicHash::hash(QByteArray::fromStdString(run.text()),
                                    QCryptographicHash::Sha256)
               .toHex())},
      {"runtime", manifest_}};
  if (!resumeFrom_.isEmpty()) {
    meta.insert("resumedFrom", options.sessionId);
    meta.insert("historyPrefixFrames", prefixFrames_);
  }
  save(directory_ + "/run.json", QJsonDocument(meta).toJson());
  log_.setFileName(directory_ + "/console.log");
  if (!log_.open(QIODevice::WriteOnly))
    fail(QString::fromUtf8("ログを保存できません。"));
  decoder_.resetState();
  stopped_ = false;
  auto env = QProcessEnvironment::systemEnvironment();
  if (rankLogs_.empty()) env.remove("OMX_DESKTOP_RANK_LOGS");
  else env.insert("OMX_DESKTOP_RANK_LOGS", "1");
  env.insert("OMP_NUM_THREADS", QString::number(options.threads));
  env.insert("OMP_DYNAMIC", "FALSE");
  // These switches belong to the Qt verifier, not to the scientific engine.
  for (const auto &key : env.keys())
    if (key.startsWith("OPENMX_VERIFY_", Qt::CaseInsensitive)) env.remove(key);
  env.remove("OPENMX_TEST_RUNTIME_MANIFEST");
  env.insert("OMX_DESKTOP_CHECKPOINT", "1");
  if (!resumeFrom_.isEmpty() && stdoutLevel <= 0) env.insert("OMX_DESKTOP_RESTART_REPORT", "1");
  else env.remove("OMX_DESKTOP_RESTART_REPORT");
  env.insert("OPENMX_GPU", options.cuda ? "1" : "0");
  env.insert("OPENBLAS_NUM_THREADS", "1");
  env.insert("MSMPI_BIN", QDir::toNativeSeparators(root_ + "/runtime/mpi"));
  env.insert("PATH", root_ + "/runtime/mpi;" + root_ + "/runtime/" +
                         (options.cuda ? "cuda" : "cpu") + ";" +
                         env.value("PATH"));
  if (options.cuda) {
    env.insert("CUDA_VISIBLE_DEVICES", options.devices);
    env.insert("OMX_DESKTOP_GPU_COUNT", QString::number(options.devices.count(',') + 1));
  }
  process_.setProcessEnvironment(env);
  process_.setWorkingDirectory(directory_);
  QStringList args;
  if (options.ranks > 1) {
    process_.setProgram(launcher);
    args << "-n" << QString::number(options.ranks) << engine;
  } else
    process_.setProgram(engine);
  args << "input.dat" << "-nt" << QString::number(options.threads);
  process_.setArguments(args);
  if (output)
    output(QString::fromUtf8("計算結果の保存先: ") + destination_ + "\n");
  if (prepared) prepared(destination_, systemName_);
  previewTimer_.start();
  trajectoryTimer_.start();
  process_.start();
}
void Runner::resetCudaOutput(bool cuda, const QString &devices) {
  cudaRun_ = cuda;
  deviceSolve_ = false;
  cudaError_.clear();
  cudaDevices_ = devices;
  const int count = devices.count(',') + 1;
  cudaRecord_ = "OPENMX_CUDA_SOLVE devices=" + QByteArray::number(count)
                + (count == 1 ? " solver=cuSOLVERDn FP64" : " solver=cuSOLVERMg FP64");
}
void Runner::consume(bool final) {
  // Direct engine output on one rank, or diagnostics from mpiexec itself.
  appendOutputLines(processPartial_, process_.readAllStandardOutput(), final);
}
void Runner::appendOutputLines(QByteArray &partial, QByteArrayView bytes, bool final) {
  const auto newline = bytes.lastIndexOf('\n');
  if (newline < 0) {
    if (!bytes.empty()) partial.append(bytes.data(), bytes.size());
  } else {
    partial.append(bytes.data(), newline + 1);
    recordOutput(partial);
    partial = QByteArray(bytes.data() + newline + 1, bytes.size() - newline - 1);
  }
  // A crash or an exit diagnostic may leave a genuine unterminated line.
  if (final && !partial.isEmpty()) {
    partial += '\n';
    recordOutput(partial);
    partial.clear();
  }
}
void Runner::readRankLogs(bool final) {
  if (rankLogs_.empty()) return;
  char buffer[64 * 1024];
  for (auto &reader : rankLogs_) {
    QFile &file = reader->file;
    if (!file.isOpen() && !file.open(QIODevice::ReadOnly | QIODevice::Unbuffered)) {
      if (final && file.exists()) rankReadError_ = file.fileName() + " — " + file.errorString();
      continue;
    }
    // Each poll reads a bounded chunk per stream directly from its open
    // handle. Windows directory entries can have a stale size during a run.
    qint64 count;
    do {
      count = file.read(buffer, sizeof buffer);
      if (count > 0) appendOutputLines(reader->partial, {buffer, count}, false);
    } while (final && count > 0);
    if (final) {
      if (count < 0) rankReadError_ = file.fileName() + " — " + file.errorString();
      appendOutputLines(reader->partial, {}, true);
    }
  }
  if (final) rankLogs_.clear();
}
void Runner::recordOutput(const QByteArray &bytes) {
  if (bytes.isEmpty())
    return;
  // Every batch contains complete lines from one stream.
  if (!resumeFrom_.isEmpty()) {
    restartFound_ |= bytes.contains("<Restart>  Found restart files");
    restartRejected_ |= bytes.contains("<Restart>  Could not find restart files");
  }
  normalBanner_ |= bytes.contains("The calculation was normally finished.");
  if (cudaRun_) {
    const auto start = bytes.lastIndexOf("OpenMX native CUDA:");
    if (start >= 0) cudaError_ = QString::fromUtf8(bytes.mid(start).split('\n').first()).trimmed();
  }
  if ((!cudaRun_ || !bytes.contains(cudaRecord_)) &&
      (resumeFrom_.isEmpty() || !bytes.contains("OMX_DESKTOP_RESTART "))) {
    writeOutput(bytes);
    return;
  }
  QByteArrayView rest(bytes);
  while (!rest.empty()) {
    const auto length = rest.indexOf('\n') + 1;
    const auto line = rest.first(length);
    rest = rest.sliced(length);
    const auto payload = line.trimmed();
    if (cudaRun_ && payload == cudaRecord_) {
      // Independent MPI grid roots can report the same successful solve.
      // Flush around this single line so a verbose burst cannot clip it.
      if (!deviceSolve_) {
        deviceSolve_ = true;
        const auto status = confirmedCudaText(cudaDevices_);
        flushPreview();
        writeOutput(status.toUtf8() + " | " + cudaRecord_ + "\n");
        flushPreview();
        if (cudaConfirmed) cudaConfirmed(status);
      }
    } else if (!resumeFrom_.isEmpty() && payload == "OMX_DESKTOP_RESTART read") {
      restartFound_ = true;
    } else if (!resumeFrom_.isEmpty() && payload == "OMX_DESKTOP_RESTART rejected") {
      restartRejected_ = true;
      writeOutput("<Restart>  Could not find restart files\n");
    } else {
      writeOutput(line);
    }
  }
}
void Runner::writeOutput(QByteArrayView bytes) {
  if (log_.isOpen()) log_.write(bytes.data(), bytes.size());
  pendingPreview_ += decoder_(bytes);
  constexpr int previewLimit = 8192;
  if (pendingPreview_.size() > previewLimit) {
    // Every source now delivers whole lines. Do not show the clipped tail
    // of an old line when a burst exceeds the live preview budget.
    const auto newline = pendingPreview_.indexOf('\n', pendingPreview_.size() - previewLimit - 1);
    pendingPreview_.remove(0, newline + 1);
    previewSkipped_ = true;
  }
}
void Runner::flushPreview() {
  if (log_.isOpen()) log_.flush();
  if (pendingPreview_.isEmpty() && !previewSkipped_) return;
  if (previewSkipped_) pendingPreview_.prepend(QStringLiteral("\n…（全出力は console.log に保存）\n"));
  if (output) output(pendingPreview_);
  pendingPreview_.clear();
  previewSkipped_ = false;
}
void Runner::pollTrajectory() {
  const auto path = directory_ + "/" + systemName_ + ".md";
  if (!QFileInfo::exists(path)) return;
  try {
    const auto previous = trajectory_ ? trajectory_->size() : 0;
    if (trajectory_) trajectory_->refresh();
    else trajectory_ = std::make_unique<Trajectory>(QFileInfo(path).filesystemFilePath(), reference_);
    if (trajectoryReady && previous != trajectory_->size() && trajectory_->size()) {
      auto frame = std::make_shared<Frame>(trajectory_->frame(trajectory_->size() - 1));
      trajectoryReady(std::make_shared<Trajectory>(*trajectory_), std::move(frame));
    }
  } catch (const std::exception &error) {
    if (output) output(QString::fromUtf8(error.what()) + "\n");
  }
}
// The legacy executable also returns 0 for some input errors and when a
// maximum iteration count is reached. Read scientific outcomes independently.
bool Runner::assess(int code, bool stopped) {
  const QString stem = directory_ + "/" + systemName_;
  int records = 0, frames = 0, unconverged = 0;
  bool intact = true;
  double energy = 0, force = 0;
  const bool npt = mode_.startsWith("npt_");
  QFile ene(stem + (npt ? ".npt.ene" : ".ene")), md(stem + ".md");
  if (ene.open(QIODevice::ReadOnly)) {
    while (!ene.atEnd()) {
      const auto line = ene.readLine().simplified();
      if (line.isEmpty() || (npt && line.startsWith('#'))) continue;
      const auto v = line.split(' ');
      bool goodE = false, goodF = false, goodStep = false;
      if (v.size() < (npt ? 10 : 30)) { intact = false; break; }
      const int step = v[0].toInt(&goodStep);
      // NPT_VS_WV writes electronic Utot in .npt.ene column 6; the
      // ordinary .ene uses column 15, and column 30 is the free-atom force.
      energy = v[npt ? 5 : 14].toDouble(&goodE);
      if (npt) {
        const double volume = v[2].toDouble(&goodF);
        goodF = goodF && std::isfinite(volume) && volume > 0;
      } else force = v[29].toDouble(&goodF);
      if (!goodStep || step != records + 1 || !goodE || !goodF ||
          !std::isfinite(energy) || !std::isfinite(force)) { intact = false; break; }
      ++records;
    }
  }
  if (md.open(QIODevice::ReadOnly)) {
    while (!md.atEnd()) {
      const auto count = md.readLine().trimmed();
      if (count.isEmpty()) continue;
      bool ok = false;
      const int atoms = count.toInt(&ok);
      if (!ok || atoms < 1 || atoms > 1000000 || md.atEnd()) { intact = false; break; }
      const auto title = md.readLine().simplified().split(' ');
      if (!title.contains("scf_conv=1")) ++unconverged;
      for (int i = 0; i < atoms; ++i) {
        if (md.atEnd() || md.readLine().trimmed().isEmpty()) { intact = false; break; }
      }
      if (!intact) break;
      ++frames;
    }
  }
  QString state;
  if (stopped) {
    state = "stopped"; resultMessage_ = QString::fromUtf8("計算を停止しました。");
  } else if (code != 0 || (cudaRun_ && !deviceSolve_) || !normalBanner_ || !intact || frames == 0 ||
             records != frames || !QFileInfo::exists(stem + ".out")) {
    state = "failed"; resultMessage_ = QString::fromUtf8("計算を完了できませんでした。console.log を確認してください。");
    if (!cudaError_.isEmpty()) resultMessage_ += "\n" + cudaError_;
  } else if (unconverged) {
    state = "scf-not-converged";
    resultMessage_ = QString::fromUtf8("%1 ステップでSCFが未収束です。").arg(unconverged);
  } else if (mode_ == "nomd") {
    state = "complete"; resultMessage_ = QString::fromUtf8("SCFが収束しました。");
  } else if (mode_ == "opt") {
    const bool converged = force < forceCriterion_;
    state = converged ? "complete" : "force-not-converged";
    resultMessage_ = (converged ? QString::fromUtf8("構造最適化が収束しました。")
                                : QString::fromUtf8("力が収束する前に最適化が終了しました。"))
                   + QString::fromUtf8(" 最大力 %1 Ha/bohr（基準 %2）。")
                     .arg(force, 0, 'g', 7).arg(forceCriterion_, 0, 'g', 7);
  } else if (mode_.startsWith("nv") || mode_.startsWith("npt")) {
    state = frames == plannedSteps_ ? "complete" : "incomplete";
    resultMessage_ = QString::fromUtf8("MD: %1 / %2 ステップを保存しました。").arg(frames).arg(plannedSteps_);
  } else {
    // Cell and quasi-Newton optimizers have their own stopping criteria.
    state = "finished"; resultMessage_ = QString::fromUtf8("最適化が終了しました。収束条件は .out で確認できます。");
  }
  if (records > 0 && intact)
    resultMessage_ += QString::fromUtf8(" 最終全エネルギー %1 Ha。").arg(energy,0,'g',12);
  resultStatus_ = state;
  QJsonObject result{{"status",state},{"processExitCode",code},{"frames",frames},
                     {"unconvergedScfFrames",unconverged},{"normalEnd",normalBanner_}};
  if (!resumeFrom_.isEmpty()) result.insert("readRestart", restartFound_ && !restartRejected_);
  if (cudaRun_) { result.insert("cudaSolve", deviceSolve_); if (!cudaError_.isEmpty()) result.insert("cudaError", cudaError_); }
  if (records > 0 && intact) result.insert("lastEnergyHa",energy);
  if (mode_ == "opt" && records > 0 && intact) result.insert("maxForceHaBohr",force);
  try { save(directory_ + "/result.json", QJsonDocument(result).toJson()); }
  catch (const std::exception &e) { if (output) output(QString::fromUtf8(e.what()) + "\n"); }
  return state == "complete" || state == "finished";
}
void Runner::finish(int code, bool stopped) {
  bool complete = false;
  try {
    if (!resumeFrom_.isEmpty()) {
      if (stopped || code != 0 || !normalBanner_ || !restartFound_ || restartRejected_)
        fail(QStringLiteral("継続計算を完了できませんでした。前回の再開データを保持しました。"));
      joinTrajectory(resumeFrom_, directory_, systemName_, mode_.startsWith("npt"), prefixFrames_);
      trajectory_.reset();
      pollTrajectory();
    }
    complete = assess(code, stopped);
    if (!rankReadError_.isEmpty())
      fail(QStringLiteral("MPIランクのログを読み取れませんでした。 ") + rankReadError_);
    if (!resumeFrom_.isEmpty() && resultStatus_ == "failed")
      fail(resultMessage_);
    publishResultFiles(directory_, destination_);
    directory_ = destination_;
    if (trajectory_ && trajectory_->size() && trajectoryReady) {
      trajectory_->relocate(QFileInfo(directory_ + "/" + systemName_ + ".md").filesystemFilePath());
      auto last = std::make_shared<Frame>(trajectory_->frame(trajectory_->size() - 1));
      trajectoryReady(std::make_shared<Trajectory>(*trajectory_), std::move(last));
    }
  } catch (const std::exception &error) {
    work_->setAutoRemove(false);
    complete = false;
    resultMessage_ = QString::fromUtf8(error.what()) + QStringLiteral(" 今回の計算フォルダー: ") + work_->path();
    if (output) output(resultMessage_ + "\n");
    if (prepared) prepared(work_->path(), systemName_);
  }
  work_.reset();
  if (finished) finished(code, stopped, complete);
}
void Runner::stop() {
  if (!running())
    return;
  stopped_ = true;
#ifdef Q_OS_WIN
  if (windowsJob_)
    TerminateJobObject(static_cast<HANDLE>(windowsJob_), 1);
  else
    process_.kill();
#else
  process_.kill();
#endif
}

CalculationController::CalculationController(QObject *parent)
    : QObject(parent), worker_(new Runner) {
  worker_->moveToThread(&thread_);
  connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
  worker_->prepared = [this](QString dir, QString name) {
    QMetaObject::invokeMethod(this, [this, dir, name]{ directory_ = dir; systemName_ = name; });
  };
  worker_->output = [this](const QString &text) {
    QMetaObject::invokeMethod(this, [this, text]{ if (output) output(text); });
  };
  worker_->cudaConfirmed = [this](const QString &status) {
    QMetaObject::invokeMethod(this, [this, status]{ if (cudaConfirmed) cudaConfirmed(status); });
  };
  worker_->trajectoryReady = [this](TrajectorySnapshot trajectory, FrameSnapshot frame) {
    QMetaObject::invokeMethod(this, [this, trajectory, frame] {
      if (trajectoryReady) trajectoryReady(trajectory, frame);
    });
  };
  worker_->finished = [this](int code, bool stopped, bool complete) {
    const auto message = worker_->resultMessage();
    QMetaObject::invokeMethod(this, [this, code, stopped, complete, message] {
      active_ = false;
      resultMessage_ = message;
      if (finished) finished(code, stopped, complete);
    });
  };
  thread_.start();
}
CalculationController::~CalculationController() {
  if (thread_.isRunning()) {
    QMetaObject::invokeMethod(worker_, [worker = worker_]{ worker->stop(); }, Qt::BlockingQueuedConnection);
    thread_.quit();
    thread_.wait();
  }
}
void CalculationController::start(const Document &document, const RunOptions &options) {
  if (active_) fail(QStringLiteral("計算は実行中です。"));
  active_ = true;
  directory_.clear();
  systemName_.clear();
  QMetaObject::invokeMethod(worker_, [this, document, options] {
    try {
      worker_->reloadManifest();
      worker_->start(document, options);
    } catch (const std::exception &error) {
      const auto message = QString::fromUtf8(error.what());
      QMetaObject::invokeMethod(this, [this, message] {
        active_ = false;
        resultMessage_ = message;
        if (output) output(message + "\n");
        if (finished) finished(-1, false, false);
      });
    }
  });
}
void CalculationController::stop() {
  if (active_) QMetaObject::invokeMethod(worker_, [worker = worker_]{ worker->stop(); });
}
