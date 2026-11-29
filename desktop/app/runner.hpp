// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <QFile>
#include <QJsonObject>
#include <QObject>
#include <QProcess>
#include <QStringConverter>
#include <functional>
#include <openmx/desktop/document.hpp>

struct RunOptions {
  bool cuda = false;
  int ranks = 1, threads = 1;
  QString devices = "0", outputRoot;
};
class Runner : public QObject {
public:
  explicit Runner(QObject *parent = nullptr);
  ~Runner() override;
  QString runtimeProblem(bool cuda, int ranks) const;
  void start(const openmx::desktop::Document &document,
             const RunOptions &options);
  void stop();
  bool running() const;
  QString directory() const { return directory_; }
  QString systemName() const { return systemName_; }
  std::function<void(const QString &)> output;
  std::function<void(int, bool)> finished;

private:
  QString verifiedFile(const QJsonObject &item) const;
  void consume();
  void *windowsJob_ = nullptr;
  QProcess process_;
  QFile log_;
  QStringDecoder decoder_{QStringDecoder::Utf8};
  QString root_, directory_, systemName_;
  QJsonObject manifest_;
  bool stopped_ = false;
};
