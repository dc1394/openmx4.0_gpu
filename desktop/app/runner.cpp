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
  QFile f(root_ + "/runtime/manifest.json");
  if (f.open(QIODevice::ReadOnly)) {
    QJsonParseError error;
    const auto json = QJsonDocument::fromJson(f.readAll(), &error);
    if (error.error == QJsonParseError::NoError && json.isObject())
      manifest_ = json.object();
  }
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
            if (finished)
              finished(status == QProcess::NormalExit ? code : -1, stopped_);
          });
  connect(&process_, &QProcess::errorOccurred, this,
          [this](QProcess::ProcessError error) {
            if (output)
              output(process_.errorString() + "\n");
            if (error == QProcess::FailedToStart) {
              log_.close();
              if (finished)
                finished(-1, false);
            }
          });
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
QString Runner::runtimeProblem(bool cuda, int ranks) const {
  try {
    if (manifest_.value("format").toInt() != 1 ||
        manifest_.value("validation").toString() != "passed")
      return QString::fromUtf8("検証済みのWindows計算本体が同梱されていません。"
                               "このビルドでは計算を開始できません。");
    const auto engine = manifest_.value(cuda ? "cuda" : "cpu").toObject();
    (void)verifiedFile(engine);
    const auto features = engine.value("features").toArray();
    for (const QString &feature :
         {"scf", "relaxation", "variable-cell", "nve", "nvt", "npt",
          "noncollinear", "soc", "dft-u", "hybrid-collinear", "bands", "dos",
          "pdos", "mo"})
      if (!features.contains(feature))
        return QString::fromUtf8("同梱計算本体で未検証の機能: ") + feature;
    if (ranks > 1)
      (void)verifiedFile(manifest_.value("mpi").toObject());
    if (cuda && !features.contains("multi-gpu"))
      return QString::fromUtf8("同梱CUDA計算本体は複数GPUで未検証です。");
    return {};
  } catch (const std::exception &e) {
    return QString::fromUtf8(e.what());
  }
}
void Runner::start(const Document &original, const RunOptions &options) {
  if (running())
    fail(QString::fromUtf8("計算は実行中です。"));
  const auto error = runtimeProblem(options.cuda, options.ranks);
  if (!error.isEmpty())
    fail(error);
  const auto problems = original.problems();
  if (!problems.empty())
    throw std::runtime_error(problems.front());
  if (options.ranks < 1 || options.threads < 1)
    fail(QString::fromUtf8("MPIとOpenMPの並列数は1以上にしてください。"));
  Document run = original;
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
    run.set("scf.eigen.lib", "elpa2");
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
  env.insert("PATH", root_ + "/runtime/mpi;" + root_ + "/runtime/" +
                         (options.cuda ? "cuda" : "cpu") + ";" +
                         env.value("PATH"));
  if (options.cuda) {
    if (!QRegularExpression("^[0-9]+(,[0-9]+)*$")
             .match(options.devices)
             .hasMatch())
      fail(QString::fromUtf8(
          "GPU番号は 0 または 0,1 の形式で指定してください。"));
    env.insert("CUDA_VISIBLE_DEVICES", options.devices);
  } else
    env.insert("OPENMX_GPU", "0");
  process_.setProcessEnvironment(env);
  process_.setWorkingDirectory(directory_);
  const auto engine =
      verifiedFile(manifest_.value(options.cuda ? "cuda" : "cpu").toObject());
  QStringList args;
  if (options.ranks > 1) {
    process_.setProgram(verifiedFile(manifest_.value("mpi").toObject()));
    args << "-n" << QString::number(options.ranks) << engine;
  } else
    process_.setProgram(engine);
  args << "input.dat";
  process_.setArguments(args);
  if (output)
    output(QString::fromUtf8("計算フォルダー: ") + directory_ + "\n");
  process_.start();
}
void Runner::consume() {
  const auto bytes = process_.readAllStandardOutput();
  if (bytes.isEmpty())
    return;
  if (log_.isOpen()) {
    log_.write(bytes);
    log_.flush();
  }
  if (output)
    output(decoder_(bytes));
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
