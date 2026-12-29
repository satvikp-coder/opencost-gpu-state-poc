package main

import (
	"strings"
	"testing"
)

func TestRunTextStartsWithSyntheticBanner(t *testing.T) {
	var sb strings.Builder
	if err := run(&sb, "text"); err != nil {
		t.Fatal(err)
	}
	out := sb.String()
	if !strings.HasPrefix(out, "All data below is synthetic") {
		t.Fatalf("first line must say the data is synthetic: %q", out[:60])
	}
	if strings.Count(out, "### ") != 2 {
		t.Fatalf("want two tables:\n%s", out)
	}
	if err := run(&sb, "xml"); err == nil {
		t.Fatal("unknown format must error")
	}
}
