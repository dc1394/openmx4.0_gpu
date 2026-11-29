// SPDX-License-Identifier: GPL-3.0-or-later
#include "runner.hpp"
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSaveFile>
#include <QUuid>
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
Runner::Runner(QObject *parent)
    : QObject(parent), root_(QCoreApplication::applicationDirPath()) {
  reloadManifest();
  process_.setProcessChannelMode(QProcess::MergedChannels);
#ifdef Q_OS_WIN
  process_.setCreateProcessArgumentsModifier(
      [](QProcess::CreateProcessArguments *args) {
        args->flags |= CREATE_NO_WINDOW | CREATE_SUSPENDED;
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
            consume();
            log_.close();
#ifdef Q_OS_WIN
            if (windowsJob_) {
              CloseHandle(static_cast<HANDLE>(windowsJob_));
              windowsJob_ = nullptr;
            }
#endif
            const int exitCode = status == QProcess::NormalExit ? code : -1;
            const bool complete = assess(exitCode, stopped_);
            if (finished)
              finished(exitCode, stopped_, complete);
          });
  connect(&process_, &QProcess::errorOccurred, this,
          [this](QProcess::ProcessError error) {
            if (output)
              output(process_.errorString() + "\n");
            if (error == QProcess::FailedToStart) {
              log_.close();
              assess(-1, false);
              if (finished)
                finished(-1, false, false);
            }
          });
}
void Runner::reloadManifest() {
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
QString Runner::verifiedFile(const QJsonObject &item) const {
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
QString Runner::runtimeProblem(bool cuda, int ranks, const Document *doc, int gpuCount) const {
  if (manifest_.value("format").toInt() != 2 || manifest_.value("validation").toString() != "passed")
    return QString::fromUtf8("この配布物には検証済みのWindows計算本体がありません。");
  const auto engine = manifest_.value(cuda ? "cuda" : "cpu").toObject();
  if (engine.isEmpty())
    return cuda ? QString::fromUtf8("この版にはCUDAエンジンが同梱されていません。")
                : QString::fromUtf8("CPUエンジンが同梱されていません。");
  QStringList required;
  if (ranks > 1) required << "mpi";
  if (cuda && gpuCount > engine.value("testedDeviceCount").toInt(1))
    return QString::fromUtf8("この配布物で検証したGPU台数を超えています。");
  if (cuda && gpuCount > 1) required << "multi-gpu";
  if (doc) {
    const auto val = [doc](const char *key, const char *fallback) {
      return QString::fromStdString(lower(doc->value(key, fallback)));
    };
    const auto enabled = [&](const char *key) {
      const auto v = val(key, "off");
      return v == "on" || v == "yes" || v == "true" || v == "1";
    };
    required << "md:" + val("MD.Type","nomd")
             << "solver:" + val("scf.EigenvalueSolver","cluster")
             << "spin:" + val("scf.SpinPolarization","off")
             << "xc:" + val("scf.XcType","gga-pbe");
    if (enabled("scf.SpinOrbit.Coupling")) required << "soc";
    if (enabled("scf.Hubbard.U")) required << "dft-u";
    if (enabled("Band.dispersion")) required << "bands";
    if (enabled("Dos.fileout") || enabled("DosGauss.fileout")) required << "dos";
    if (enabled("MO.fileout")) required << "mo";
    if (enabled("scf.restart"))
      return QString::fromUtf8("新しい計算フォルダーには再開データがありません。scf.restart を off にしてください。");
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
  bannerTail_.clear();
  resultMessage_.clear();
  const auto structure = run.structure();
  systemName_ = QString::fromStdString(run.value("System.Name", "openmx"));
  systemName_.replace(QRegularExpression("[^A-Za-z0-9_-]"), "_");
  if (systemName_.isEmpty())
    systemName_ = "openmx";
  const QString runId =
      QDateTime::currentDateTime().toString("yyyyMMdd-HHmmss-zzz") + "-" +
      QUuid::createUuid().toString(QUuid::Id128).left(8);
  directory_ =
      QDir(options.outputRoot).absoluteFilePath(systemName_ + "-" + runId);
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
  run.set("System.Name", systemName_.toStdString());
  run.set("System.CurrrentDirectory", "./");
  run.set("DATA.PATH", "data");
  run.set("level.of.stdout", "2");
  if (!options.cuda)
    run.set("scf.eigen.lib", engineInfo.value("eigensolver").toString().toStdString());
  else if (!QString::fromStdString(run.value("scf.eigen.lib", "gpusolver"))
                .startsWith("gpusolver"))
    run.set("scf.eigen.lib", "gpusolver");
  save(directory_ + "/source.dat", QByteArray::fromStdString(original.text()));
  save(directory_ + "/input.dat", QByteArray::fromStdString(run.text()));
  QJsonObject meta{
      {"system", systemName_},
      {"createdUtc",
       QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
      {"backend", options.cuda ? "CUDA" : "CPU"},
      {"ranks", options.ranks},
      {"threads", options.threads},
      {"devices", options.devices},
      {"inputSha256",
       QString::fromLatin1(
           QCryptographicHash::hash(QByteArray::fromStdString(run.text()),
                                    QCryptographicHash::Sha256)
               .toHex())},
      {"runtime", manifest_}};
  save(directory_ + "/run.json", QJsonDocument(meta).toJson());
  log_.setFileName(directory_ + "/console.log");
  if (!log_.open(QIODevice::WriteOnly))
    fail(QString::fromUtf8("ログを保存できません。"));
  decoder_.resetState();
  stopped_ = false;
  auto env = QProcessEnvironment::systemEnvironment();
  env.insert("OMP_NUM_THREADS", QString::number(options.threads));
  env.insert("OMP_DYNAMIC", "FALSE");
  env.insert("OPENBLAS_NUM_THREADS", "1");
  env.insert("MSMPI_BIN", QDir::toNativeSeparators(root_ + "/runtime/mpi"));
  env.insert("PATH", root_ + "/runtime/mpi;" + root_ + "/runtime/" +
                         (options.cuda ? "cuda" : "cpu") + ";" +
                         env.value("PATH"));
  if (options.cuda) {
    env.insert("CUDA_VISIBLE_DEVICES", options.devices);
    env.insert("OPENMX_WINDOWS_GPU_COUNT",QString::number(options.devices.count(',')+1));
  } else
    env.insert("OPENMX_GPU", "0");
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
    output(QString::fromUtf8("計算フォルダー: ") + directory_ + "\n");
  process_.start();
}
void Runner::consume() {
  const auto bytes = process_.readAllStandardOutput();
  if (bytes.isEmpty())
    return;
  const auto tail = bannerTail_ + bytes;
  normalBanner_ = normalBanner_ || tail.contains("The calculation was normally finished.");
  bannerTail_ = tail.right(64);
  if (log_.isOpen()) {
    log_.write(bytes);
    log_.flush();
  }
  if (output)
    output(decoder_(bytes));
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
  } else if (code != 0 || !normalBanner_ || !intact || frames == 0 ||
             records != frames || !QFileInfo::exists(stem + ".out")) {
    state = "failed"; resultMessage_ = QString::fromUtf8("計算を完了できませんでした。console.log を確認してください。");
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
  QJsonObject result{{"status",state},{"processExitCode",code},{"frames",frames},
                     {"unconvergedScfFrames",unconverged},{"normalEnd",normalBanner_}};
  if (records > 0 && intact) result.insert("lastEnergyHa",energy);
  if (mode_ == "opt" && records > 0 && intact) result.insert("maxForceHaBohr",force);
  try { save(directory_ + "/result.json", QJsonDocument(result).toJson()); }
  catch (const std::exception &e) { if (output) output(QString::fromUtf8(e.what()) + "\n"); }
  return state == "complete" || state == "finished";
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
