// lake-agent: a high-throughput edge ingestion agent written in Go.
//
// It crawls one or more source directories (e.g. a contact-center recording/transcript
// export share), and lands every new or changed file into the data lake's bronze zone
// using the SAME content-addressed layout the Python pipeline uses:
//
//	<lake>/bronze/source=<name>/ingest_date=<YYYY-MM-DD>/<sha256><ext>
//
// Features
//   - bounded worker pool (goroutines + channels) for parallel hashing/copying
//   - exactly-once landing: SHA-256 content addressing + a persistent JSONL manifest
//   - atomic writes (temp file + rename) so downstream readers never see partial objects
//   - include globs, max-file-size guard, graceful shutdown on SIGINT/SIGTERM
//   - --watch mode polls on an interval; JSON run summary on stdout for orchestration
//
// Usage:
//
//	go run . --src transcripts=../../sample_data/transcripts --lake ../../.data/lake --workers 8
//	go run . --src kb=../../sample_data/knowledge --include '*.md,*.html' --watch 30s
package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

type source struct{ Name, Path string }

type job struct {
	src  source
	path string
	info fs.FileInfo
}

// ManifestEntry is one landed object; the manifest doubles as lineage for audits.
type ManifestEntry struct {
	SHA256    string    `json:"sha256"`
	Source    string    `json:"source"`
	SourceURI string    `json:"source_uri"`
	LakeKey   string    `json:"lake_key"`
	Bytes     int64     `json:"bytes"`
	LandedAt  time.Time `json:"landed_at"`
}

type Summary struct {
	Scanned   int64         `json:"scanned"`
	Landed    int64         `json:"landed"`
	Skipped   int64         `json:"skipped_duplicates"`
	Filtered  int64         `json:"filtered"`
	Errors    int64         `json:"errors"`
	Bytes     int64         `json:"bytes_landed"`
	Duration  time.Duration `json:"-"`
	DurationS float64       `json:"duration_sec"`
}

type manifest struct {
	mu   sync.Mutex
	seen map[string]bool
	f    *os.File
	w    *bufio.Writer
}

func openManifest(path string) (*manifest, error) {
	m := &manifest{seen: map[string]bool{}}
	if f, err := os.Open(path); err == nil {
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1024*1024), 1024*1024)
		for sc.Scan() {
			var e ManifestEntry
			if json.Unmarshal(sc.Bytes(), &e) == nil {
				m.seen[e.SHA256] = true
			}
		}
		f.Close()
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, err
	}
	m.f, m.w = f, bufio.NewWriter(f)
	return m, nil
}

// claim returns true if this hash has not been landed before (and reserves it).
func (m *manifest) claim(sha string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.seen[sha] {
		return false
	}
	m.seen[sha] = true
	return true
}

func (m *manifest) release(sha string) {
	m.mu.Lock()
	delete(m.seen, sha)
	m.mu.Unlock()
}

func (m *manifest) append(e ManifestEntry) error {
	b, _ := json.Marshal(e)
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, err := m.w.Write(append(b, '\n')); err != nil {
		return err
	}
	return m.w.Flush()
}

func (m *manifest) Close() error { m.w.Flush(); return m.f.Close() }

type agent struct {
	lake     string
	include  []string
	maxBytes int64
	workers  int
	man      *manifest
	log      *slog.Logger
}

func (a *agent) matches(name string) bool {
	if len(a.include) == 0 {
		return true
	}
	for _, p := range a.include {
		if ok, _ := filepath.Match(strings.TrimSpace(p), name); ok {
			return true
		}
	}
	return false
}

func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// atomicCopy writes to a temp file in the destination dir, fsyncs, then renames.
func atomicCopy(src, dst string) (int64, error) {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, err
	}
	in, err := os.Open(src)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".landing-*")
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(tmp, in)
	if err == nil {
		err = tmp.Sync()
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(tmp.Name())
		return 0, err
	}
	return n, os.Rename(tmp.Name(), dst)
}

func (a *agent) process(j job, s *Summary) {
	sha, err := hashFile(j.path)
	if err != nil {
		atomic.AddInt64(&s.Errors, 1)
		a.log.Error("hash failed", "path", j.path, "err", err)
		return
	}
	if !a.man.claim(sha) {
		atomic.AddInt64(&s.Skipped, 1)
		return
	}
	key := fmt.Sprintf("bronze/source=%s/ingest_date=%s/%s%s", j.src.Name,
		time.Now().UTC().Format("2006-01-02"), sha, strings.ToLower(filepath.Ext(j.path)))
	n, err := atomicCopy(j.path, filepath.Join(a.lake, filepath.FromSlash(key)))
	if err != nil {
		a.man.release(sha) // allow retry on next scan
		atomic.AddInt64(&s.Errors, 1)
		a.log.Error("landing failed", "path", j.path, "err", err)
		return
	}
	abs, _ := filepath.Abs(j.path)
	if err := a.man.append(ManifestEntry{sha, j.src.Name, "file://" + filepath.ToSlash(abs), key, n, time.Now().UTC()}); err != nil {
		a.log.Error("manifest write failed", "err", err)
	}
	atomic.AddInt64(&s.Landed, 1)
	atomic.AddInt64(&s.Bytes, n)
	a.log.Debug("landed", "key", key, "bytes", n)
}

// scan walks all sources and fans files out to the worker pool.
func (a *agent) scan(ctx context.Context, sources []source) Summary {
	start := time.Now()
	var s Summary
	jobs := make(chan job, a.workers*4)
	var wg sync.WaitGroup
	for i := 0; i < a.workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				a.process(j, &s)
			}
		}()
	}
	for _, src := range sources {
		err := filepath.WalkDir(src.Path, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				atomic.AddInt64(&s.Errors, 1)
				return nil
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if d.IsDir() {
				return nil
			}
			atomic.AddInt64(&s.Scanned, 1)
			info, ierr := d.Info()
			if ierr != nil || !a.matches(d.Name()) || (a.maxBytes > 0 && info.Size() > a.maxBytes) {
				atomic.AddInt64(&s.Filtered, 1)
				return nil
			}
			select {
			case jobs <- job{src, p, info}:
			case <-ctx.Done():
				return ctx.Err()
			}
			return nil
		})
		if err != nil && !errors.Is(err, context.Canceled) {
			a.log.Error("walk failed", "source", src.Name, "err", err)
		}
	}
	close(jobs)
	wg.Wait()
	s.Duration = time.Since(start)
	s.DurationS = s.Duration.Seconds()
	return s
}

type srcFlags []source

func (f *srcFlags) String() string { return fmt.Sprint(*f) }
func (f *srcFlags) Set(v string) error {
	name, path, ok := strings.Cut(v, "=")
	if !ok || name == "" || path == "" {
		return fmt.Errorf("want name=path, got %q", v)
	}
	*f = append(*f, source{name, path})
	return nil
}

func main() {
	var sources srcFlags
	flag.Var(&sources, "src", "source as name=path (repeatable)")
	lake := flag.String("lake", ".data/lake", "data lake root directory")
	include := flag.String("include", "", "comma-separated glob patterns, e.g. '*.json,*.pdf'")
	workers := flag.Int("workers", 8, "parallel workers")
	maxMB := flag.Int64("max-mb", 512, "skip files larger than this (MB); 0 = no limit")
	watch := flag.Duration("watch", 0, "poll interval; 0 = run once")
	verbose := flag.Bool("v", false, "debug logging")
	flag.Parse()

	lvl := slog.LevelInfo
	if *verbose {
		lvl = slog.LevelDebug
	}
	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: lvl}))
	if len(sources) == 0 {
		fmt.Fprintln(os.Stderr, "at least one --src name=path is required")
		os.Exit(2)
	}
	man, err := openManifest(filepath.Join(*lake, "_manifests", "lake-agent.jsonl"))
	if err != nil {
		log.Error("manifest", "err", err)
		os.Exit(1)
	}
	defer man.Close()

	var inc []string
	if *include != "" {
		inc = strings.Split(*include, ",")
	}
	a := &agent{lake: *lake, include: inc, maxBytes: *maxMB << 20, workers: *workers, man: man, log: log}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	for {
		s := a.scan(ctx, sources)
		out, _ := json.Marshal(s)
		fmt.Println(string(out))
		if *watch == 0 || ctx.Err() != nil {
			return
		}
		select {
		case <-time.After(*watch):
		case <-ctx.Done():
			log.Info("shutting down")
			return
		}
	}
}
