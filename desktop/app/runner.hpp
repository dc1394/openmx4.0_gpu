// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QFile>
#include <QJsonObject>
#include <QByteArrayView>
#include <QObject>
#include <QThread>
#include <QTemporaryDir>
#include <QTimer>
#include <openmx/desktop/formats.hpp>
#include <QProcess>
#include <QStringConverter>
#include <functional>
#include <vector>
#include <openmx/desktop/document.hpp>

struct RunOptions {
  bool cuda = false;
  int ranks = 1, threads = 1;
  QString devices = "0", outputRoot, resumeFrom, sessionId;
};
QString confirmedCudaText(const QString &devices);
class BundledRuntime {
public:
  BundledRuntime();
  void reloadManifest();
  QString runtimeProblem(bool cuda, int ranks, const openmx::desktop::Document *doc = nullptr,
                         int gpuCount = 1) const;
protected:
  QString verifiedFile(const QJsonObject &item) const;
  QString root_;
  QJsonObject manifest_;
};

using TrajectorySnapshot = std::shared_ptr<const openmx::desktop::Trajectory>;
using FrameSnapshot = std::shared_ptr<const openmx::desktop::Frame>;
using FrameCallback = std::function<void(TrajectorySnapshot, FrameSnapshot)>;

class Runner : public QObject, public BundledRuntime {
public:
  explicit Runner(QObject *parent = nullptr);
  ~Runner() override;
  void start(const openmx::desktop::Document &document, const RunOptions &options);
  void stop();
  bool running() const;
  std::function<void(QString, QString)> prepared;
  std::function<void(const QString &)> output;
  std::function<void(const QString &)> cudaConfirmed;
  std::function<void(int, bool, bool)> finished;
  FrameCallback trajectoryReady;
  QString resultMessage() const { return resultMessage_; }

private:
  friend struct RunnerConsoleTest;
  void resetCudaOutput(bool cuda, const QString &devices);
  void consume(bool final = false);
  void appendOutputLines(QByteArray &partial, QByteArrayView bytes, bool final);
  void recordOutput(const QByteArray &bytes);
  void writeOutput(QByteArrayView bytes);
  void readRankLogs(bool final);
  void flushPreview();
  void pollTrajectory();
  bool assess(int code, bool stopped);
  void finish(int code, bool stopped);
  void *windowsJob_ = nullptr;
  QProcess process_;
  QFile log_;
  struct RankLog {
    explicit RankLog(const QString &path) : file(path) {}
    QFile file;
    QByteArray partial;
  };
  QByteArray processPartial_;
  std::vector<std::unique_ptr<RankLog>> rankLogs_;
  QString rankReadError_;
  QTimer previewTimer_, trajectoryTimer_;
  QString pendingPreview_, cudaError_;
  bool previewSkipped_ = false;
  std::unique_ptr<openmx::desktop::Trajectory> trajectory_;
  openmx::desktop::Structure reference_;
  QStringDecoder decoder_{QStringDecoder::Utf8};
  QString directory_, destination_, systemName_, resultMessage_, mode_, resultStatus_;
  std::unique_ptr<QTemporaryDir> work_;
  double forceCriterion_ = 0;
  int plannedSteps_ = 1, prefixFrames_ = 0;
  QString resumeFrom_;
  bool restartFound_ = false, restartRejected_ = false;
  bool normalBanner_ = false, cudaRun_ = false, deviceSolve_ = false;
  QByteArray cudaRecord_;
  QString cudaDevices_;
  bool stopped_ = false;
};

// All public state and callbacks on this object belong to the GUI thread.
// Its worker owns the process tree, output files and live trajectory index.
class CalculationController : public QObject, public BundledRuntime {
public:
  explicit CalculationController(QObject *parent = nullptr);
  ~CalculationController() override;
  void start(const openmx::desktop::Document &document, const RunOptions &options);
  void stop();
  bool running() const { return active_; }
  QString directory() const { return directory_; }
  QString systemName() const { return systemName_; }
  QString resultMessage() const { return resultMessage_; }
  std::function<void(const QString &)> output;
  std::function<void(const QString &)> cudaConfirmed;
  std::function<void(int, bool, bool)> finished;
  FrameCallback trajectoryReady;
private:
  QThread thread_;
  Runner *worker_;
  QString directory_, systemName_, resultMessage_;
  bool active_ = false;
};
