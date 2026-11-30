// SPDX-License-Identifier: GPL-3.0-or-later
#include "session.hpp"
#include <openmx/desktop/formats.hpp>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSaveFile>
#include <algorithm>
#include <stdexcept>

using namespace openmx::desktop;
namespace {
void fail(const QString &message) { throw std::runtime_error(message.toStdString()); }
QByteArray readSmall(const QString &path, qint64 limit = 16000000) {
  QFile file(path);
  if (file.open(QIODevice::ReadOnly) && file.size() <= limit) return file.readAll();
  return {};
}
QString firstFile(const QDir &dir, const QStringList &names) {
  for (const auto &name : names) {
    const QFileInfo info(dir.filePath(name));
    if (info.isFile() && !info.isSymLink() && !info.isJunction() && info.size() > 0)
      return info.absoluteFilePath();
  }
  return {};
}
void copyState(const QString &from, const QString &to) {
  if (!QFile::copy(from, to)) fail(QStringLiteral("再開データを準備できません。 ") + from);
}
void append(QIODevice &out, const QByteArray &bytes) {
  if (out.write(bytes) != bytes.size()) fail(QStringLiteral("軌跡の書き込みに失敗しました。"));
}
void joinFile(const QString &previous, const QString &segment, int count, bool xyz) {
  QFile history(previous), fresh(segment);
  QSaveFile joined(segment);
  if (!history.open(QIODevice::ReadOnly) || !fresh.open(QIODevice::ReadOnly) || !joined.open(QIODevice::WriteOnly))
    fail(QStringLiteral("継続前後の軌跡を開けません。 ") + segment);
  for (int frame = 0; frame < count;) {
    auto line = history.readLine();
    if (line.isEmpty()) fail(QStringLiteral("保存済みの履歴と再開ステップが一致しません。"));
    if (line.trimmed().isEmpty()) continue;
    append(joined, line);
    if (line.startsWith('#')) continue;
    if (xyz) {
      bool ok = false;
      const int atoms = line.trimmed().toInt(&ok);
      if (!ok || atoms < 1 || atoms > 1000000) fail(QStringLiteral("保存済みの軌跡を読み取れません。"));
      for (int i = 0; i <= atoms; ++i) {
        line = history.readLine();
        if (line.trimmed().isEmpty()) fail(QStringLiteral("保存済みの軌跡が途中で終わっています。"));
        append(joined, line);
      }
    } else if (line.simplified().split(' ').value(0).toInt() != frame + 1) {
      fail(QStringLiteral("保存済みのエネルギー履歴が連続していません。"));
    }
    ++frame;
  }
  while (!fresh.atEnd()) {
    auto data = fresh.read(1024*1024);
    if (data.isEmpty() || fresh.error() != QFileDevice::NoError) fail(QStringLiteral("新しい軌跡を読み取れません。"));
    append(joined, data);
  }
  fresh.close();
  if (!joined.commit()) fail(QStringLiteral("継続後の軌跡を保存できません。"));
}
}
SavedCalculation readCalculation(const QString &directory) {
  SavedCalculation s;
  if (directory.isEmpty()) return s;
  const QDir dir(directory);
  const auto receipt = readSmall(dir.filePath("run.json"), 2000000);
  s.run = QJsonDocument::fromJson(receipt).object();
  s.result = QJsonDocument::fromJson(readSmall(dir.filePath("result.json"), 1000000)).object();
  s.system = s.run.value("system").toString();
  if (!QRegularExpression("^[A-Za-z0-9_-]+$").match(s.system).hasMatch() ||
      !s.run.contains("inputSha256") || s.result.isEmpty()) return {};
  s.source = firstFile(dir, {"OpenMX-inputs/source.dat", "source.dat", "OpenMX-inputs/input.dat", "input.dat"});
  if (s.source.isEmpty()) return {};
  s.checkpoint = firstFile(dir, {"input.dat#", s.system + ".dat#"});
  s.id = QString::fromLatin1(QCryptographicHash::hash(receipt, QCryptographicHash::Sha256).toHex());
  s.directory = dir.absolutePath();
  const QString rst = s.system + "_rst/" + s.system;
  s.restartable = !s.checkpoint.isEmpty() && !firstFile(dir,{rst+".rst1"}).isEmpty() &&
                  !firstFile(dir,{rst+".crst_check"}).isEmpty() && s.result.value("frames").toInt() > 0;
  return s;
}

int prepareContinuation(const SavedCalculation &s, Document &deck, const QString &work) {
  if (!s.restartable) fail(QStringLiteral("この計算の再開データがそろっていません。"));
  const QDir from(s.directory), to(work);
  const Document old(readSmall(s.source).toStdString());
  for (const char *key : {"System.Name","MD.Type","Atoms.Number","Species.Number","scf.SpinPolarization",
                          "scf.energycutoff","scf.Ngrid","scf.Kgrid","scf.XcType","scf.Hubbard.U","scf.SpinOrbit.Coupling",
                          "scf.EigenvalueSolver","Atoms.UnitVectors.Unit","Atoms.SpeciesAndCoordinates.Unit","MD.TimeStep"}) {
    if (lower(old.value(key)) != lower(deck.value(key)))
      fail(QStringLiteral("前回と %1 が異なります。新しい条件は「計算開始」で実行してください。").arg(key));
  }
  for (const char *key : {"Definition.of.Atomic.Species","Atoms.SpeciesAndCoordinates","Atoms.UnitVectors",
                          "MD.Fixed.XYZ","Hubbard.U.values"}) {
    if (old.block(key) != deck.block(key))
      fail(QStringLiteral("前回と %1 が異なります。新しい条件は「計算開始」で実行してください。").arg(key));
  }
  const auto mode = lower(deck.value("MD.Type","nomd"));
  const bool moving = mode != "nomd";
  const bool npt = mode.starts_with("npt");
  const int last = s.result.value("frames").toInt();
  const QString boundary = firstFile(from, {"OpenMX-boundary/state.dat"});
  Document checkpoint(readSmall(s.checkpoint).toStdString());
  int prefix = moving ? QString::fromStdString(checkpoint.value("MD.Current.Iter","0")).toInt() : 0;
  // Most fixed-cell integrators suppress the last drift. Restart immediately before
  // that step, then join the histories without duplicating the boundary frame.
  bool replay = false;
  if (moving && !npt && !boundary.isEmpty() && (last > 1 || !mode.starts_with("nv"))) {
    Document before(readSmall(boundary).toStdString());
    const int at = QString::fromStdString(before.value("MD.Current.Iter","0")).toInt();
    if (prefix == last && at == last - 1) {
      checkpoint = std::move(before);
      prefix = at;
      replay = true;
    }
  } else if (moving && prefix == last && last == QString::fromStdString(old.value("MD.maxIter","1")).toInt()) {
    // Older portable packages have the native final-coordinate deck only.
    // For Verlet the saved previous half velocity exactly reconstructs the terminal kick.
    if (mode == "nve" && last > 1 && !checkpoint.block("MD.Init.Velocity.Prev").empty()) --prefix;
    if (mode == "nvt_vs" && last > 1) {
      // Old NVT terminal decks contain the post-kick velocity but the drift
      // was skipped. Replay that kick from the velocities logged in the .md frame.
      Trajectory trajectory(QFileInfo(from.filePath(s.system+".md")).filesystemFilePath(),old.structure());
      std::vector<Vec3> velocity;
      trajectory.frame(size_t(last-1), &velocity);
      std::vector<std::string> rows;
      for (const auto &v : velocity)
        rows.push_back(std::to_string(rows.size()+1)+" "+decimal(v.x)+" "+decimal(v.y)+" "+decimal(v.z));
      checkpoint.set_block("MD.Init.Velocity",rows);
      --prefix;
    }
    if (mode == "opt") {
      if (last == 1) checkpoint = old;
      --prefix;
    }
  }
  if (moving && (prefix < 0 || prefix > last || prefix < last-1))
    fail(QStringLiteral("再開入力と保存された軌跡のステップ番号が一致しません。"));
  if (moving && QString::fromStdString(deck.value("MD.maxIter","1")).toInt() <= last)
    fail(QStringLiteral("最大ステップ数には前回の最終ステップを超える値を指定してください。"));
  if (moving) {
    for (const char *key : {"Atoms.SpeciesAndCoordinates","Atoms.UnitVectors","MD.Init.Velocity","MD.Init.Velocity.Prev",
                            "Atoms.UnitVectors.Velocity","NPT.WV.F0"}) {
      const auto rows = checkpoint.block(key);
      if (!rows.empty()) deck.set_block(key, rows);
    }
    for (const char *key : {"Atoms.SpeciesAndCoordinates.Unit","Atoms.UnitVectors.Unit","geoopt.restart","NH.R","NH.nzeta","NH.czeta"}) {
      const auto value = checkpoint.value(key);
      if (!value.empty()) deck.set(key,value);
    }
  }
  if (!checkpoint.value("scf.fixed.grid").empty()) deck.set("scf.fixed.grid",checkpoint.value("scf.fixed.grid"));
  deck.set("scf.restart","on");
  deck.erase("scf.restart.filename");
  deck.set("MD.Current.Iter",std::to_string(prefix));
  const auto sub = s.system + "_rst";
  const QDir rst(from.filePath(sub));
  const auto files = rst.entryList({s.system+".*"}, QDir::Files | QDir::NoSymLinks);
  if (QFileInfo(rst.path()).isSymLink() || QFileInfo(rst.path()).isJunction() || !to.mkpath(sub))
    fail(QStringLiteral("再開用フォルダーを開けません。"));
  const auto atoms = deck.structure().atoms.size();
  for (size_t i=1; i<=atoms; ++i)
    if (!QFileInfo(rst.filePath(s.system+".rst"+QString::number(i))).isFile())
      fail(QStringLiteral("原子 %1 の再開ファイルがありません。").arg(i));
  for (const auto &file : files) {
    if (replay && file.contains(".rst4gopt.")) continue;
    copyState(rst.filePath(file),to.filePath(sub+"/"+file));
  }
  if (replay) {
    const QDir prior(from.filePath("OpenMX-boundary"));
    for (const auto &f : prior.entryList({s.system+".rst4gopt.*"},QDir::Files | QDir::NoSymLinks))
      copyState(prior.filePath(f),to.filePath(sub+"/"+f));
  }
  return prefix;
}
void joinTrajectory(const QString &directory, const QString &work, const QString &system, bool npt, int prefixFrames) {
  if (prefixFrames <= 0) return;
  for (const QString &ext : {QStringLiteral(".md"), npt ? QStringLiteral(".npt.ene") : QStringLiteral(".ene")})
    joinFile(QDir(directory).filePath(system+ext), QDir(work).filePath(system+ext), prefixFrames, ext==".md");
}
