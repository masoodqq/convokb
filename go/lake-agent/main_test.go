package main

import (
	"context"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"testing"
)

func newTestAgent(t *testing.T, lake string) *agent {
	t.Helper()
	m, err := openManifest(filepath.Join(lake, "_manifests", "lake-agent.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return &agent{lake: lake, include: []string{"*.json"}, workers: 4, man: m,
		log: slog.New(slog.NewTextHandler(io.Discard, nil))}
}

func TestLandingIsIdempotentAndContentAddressed(t *testing.T) {
	src, lake := t.TempDir(), t.TempDir()
	os.WriteFile(filepath.Join(src, "a.json"), []byte(`{"a":1}`), 0o644)
	os.WriteFile(filepath.Join(src, "b.json"), []byte(`{"a":1}`), 0o644) // duplicate content
	os.WriteFile(filepath.Join(src, "c.txt"), []byte("ignored"), 0o644)  // filtered by glob

	a := newTestAgent(t, lake)
	s := a.scan(context.Background(), []source{{"t", src}})
	if s.Landed != 1 || s.Skipped != 1 || s.Filtered != 1 {
		t.Fatalf("first scan: %+v", s)
	}
	s = a.scan(context.Background(), []source{{"t", src}})
	if s.Landed != 0 || s.Skipped != 2 {
		t.Fatalf("second scan should land nothing: %+v", s)
	}
	// manifest survives restart
	a2 := newTestAgent(t, lake)
	if s := a2.scan(context.Background(), []source{{"t", src}}); s.Landed != 0 {
		t.Fatalf("restart re-landed data: %+v", s)
	}
	matches, _ := filepath.Glob(filepath.Join(lake, "bronze", "source=t", "*", "*.json"))
	if len(matches) != 1 {
		t.Fatalf("expected 1 landed object, got %d", len(matches))
	}
}
