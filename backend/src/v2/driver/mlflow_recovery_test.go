// Copyright 2026 The Kubeflow Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package driver

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/kubeflow/pipelines/api/v2alpha1/go/pipelinespec"
	apiV2 "github.com/kubeflow/pipelines/backend/api/v2/go_client"
	commonplugins "github.com/kubeflow/pipelines/backend/src/common/plugins"
	commonmlflow "github.com/kubeflow/pipelines/backend/src/common/plugins/mlflow"
	"github.com/kubeflow/pipelines/backend/src/common/util"
	clientmanager "github.com/kubeflow/pipelines/backend/src/v2/client_manager"
	"github.com/kubeflow/pipelines/backend/src/v2/common/plugins"
	v2mlflow "github.com/kubeflow/pipelines/backend/src/v2/common/plugins/mlflow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"
)

// mlflowRunRecord is a committed MLflow run in the test server.
type mlflowRunRecord struct {
	runID  string
	status string
	tags   map[string]string
}

// mlflowRecoveryServer is a minimal committed-state MLflow server. Unlike a
// stateless handler, runs/search reflect every run created so far, which is
// what lookup-based recovery depends on.
type mlflowRecoveryServer struct {
	*httptest.Server
	mu          sync.Mutex
	runs        []mlflowRunRecord
	createCalls int
}

func newMLflowRecoveryServer(t *testing.T) *mlflowRecoveryServer {
	t.Helper()
	s := &mlflowRecoveryServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(s.handle))
	t.Cleanup(s.Server.Close)
	return s
}

var mlflowTagFilterPattern = regexp.MustCompile("tags\\.[`\"]([^`\"]+)[`\"] = '([^']*)'")

func mlflowRunMatchesFilter(tags map[string]string, filter string) bool {
	for _, match := range mlflowTagFilterPattern.FindAllStringSubmatch(filter, -1) {
		if tags[match[1]] != match[2] {
			return false
		}
	}
	return true
}

func (s *mlflowRecoveryServer) handle(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	switch r.URL.Path {
	case "/api/2.0/mlflow/runs/search":
		var req struct {
			Filter string `json:"filter"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		s.mu.Lock()
		var matched []map[string]interface{}
		for _, run := range s.runs {
			if mlflowRunMatchesFilter(run.tags, req.Filter) {
				matched = append(matched, map[string]interface{}{
					"info": map[string]interface{}{"run_id": run.runID, "status": run.status},
				})
			}
		}
		s.mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]interface{}{"runs": matched})
	case "/api/2.0/mlflow/runs/create":
		var req struct {
			Tags []struct {
				Key   string `json:"key"`
				Value string `json:"value"`
			} `json:"tags"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		tags := make(map[string]string, len(req.Tags))
		for _, tg := range req.Tags {
			tags[tg.Key] = tg.Value
		}
		s.mu.Lock()
		s.createCalls++
		id := fmt.Sprintf("mlflow-nested-%d", s.createCalls)
		s.runs = append(s.runs, mlflowRunRecord{runID: id, status: "RUNNING", tags: tags})
		s.mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"run": map[string]interface{}{"info": map[string]interface{}{"run_id": id, "status": "RUNNING"}},
		})
	case "/api/2.0/mlflow/runs/update":
		var req struct {
			RunID  string `json:"run_id"`
			Status string `json:"status"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		s.mu.Lock()
		for i := range s.runs {
			if s.runs[i].runID == req.RunID {
				s.runs[i].status = req.Status
			}
		}
		s.mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"run": map[string]interface{}{"info": map[string]interface{}{"run_id": req.RunID}},
		})
	case "/api/2.0/mlflow/runs/log-batch":
		_, _ = w.Write([]byte(`{}`))
	default:
		http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
	}
}

func (s *mlflowRecoveryServer) creates() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.createCalls
}

// observedTaskInfo snapshots the identity fields a driver built before any
// test-only generation injection.
type observedTaskInfo struct {
	name           string
	runID          string
	parentTaskID   string
	scopePath      string
	taskType       apiV2.PipelineTask_TaskType
	driverType     string
	iterationIndex *int64
	hasGeneration  bool
}

// generationRecordingDispatcher wraps a real TaskPluginDispatcherImpl backed
// by a real MLflowHandler. It records the TaskInfo each driver constructs,
// then injects a test-controlled DriverRetryGeneration before delegating.
//
// The injection stands in for the live generation propagation that PR #14622
// owns: on current main every driver call site passes nil, so this seam is
// the only way to exercise identity-scoped recovery through the real driver
// path. It does not claim production wiring exists.
type generationRecordingDispatcher struct {
	plugins.TaskPluginDispatcher
	generation *int64
	mu         sync.Mutex
	observed   []observedTaskInfo
}

func (d *generationRecordingDispatcher) OnTaskStart(ctx context.Context, info *plugins.TaskInfo) (*plugins.TaskStartResult, error) {
	d.mu.Lock()
	observed := observedTaskInfo{
		name:           info.Name,
		runID:          info.RunID,
		parentTaskID:   info.ParentTaskID,
		scopePath:      info.ScopePath,
		taskType:       info.TaskType,
		driverType:     info.DriverType,
		iterationIndex: info.IterationIndex,
		hasGeneration:  info.HasDriverRetryGeneration(),
	}
	d.observed = append(d.observed, observed)
	d.mu.Unlock()

	info.DriverRetryGeneration = d.generation
	return d.TaskPluginDispatcher.OnTaskStart(ctx, info)
}

func (d *generationRecordingDispatcher) observedInfos() []observedTaskInfo {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]observedTaskInfo(nil), d.observed...)
}

func newMLflowRecoveryDispatcher(t *testing.T, server *mlflowRecoveryServer, generation *int64) *generationRecordingDispatcher {
	t.Helper()
	handler, err := v2mlflow.NewMLflowTaskHandler(&commonmlflow.MLflowRuntimeConfig{
		Endpoint:     server.URL,
		ParentRunID:  "kfp-parent-run",
		ExperimentID: "exp-1",
		AuthType:     commonplugins.AuthTypeNone,
		Timeout:      "5s",
	})
	require.NoError(t, err)
	dispatcher, err := plugins.NewTaskPluginDispatcherImpl([]plugins.TaskPluginHandler{handler})
	require.NoError(t, err)
	return &generationRecordingDispatcher{TaskPluginDispatcher: dispatcher, generation: generation}
}

func persistedMLflowRunID(task *apiV2.PipelineTask) string {
	return task.GetStatusMetadata().GetCustomProperties()["plugins.mlflow.run_id"].GetStringValue()
}

// stripPersistedMLflowRunID simulates the #16733 failure window: MLflow
// committed the nested run, but the driver exited before KFP persisted
// plugins.mlflow.run_id, so the stored task no longer carries it.
func stripPersistedMLflowRunID(t *testing.T, tc *TestContext, task *apiV2.PipelineTask) {
	t.Helper()
	task.StatusMetadata.CustomProperties = map[string]*structpb.Value{}
	_, err := tc.ClientManager.KFPAPIClient().UpdateTask(context.Background(), &apiV2.UpdateTaskRequest{
		TaskId: task.GetTaskId(),
		Task:   task,
		RunId:  task.GetRunId(),
	})
	require.NoError(t, err)
}

// assertDriverBuiltIdentity verifies the driver constructed the canonical
// task identity from persisted KFP state and reported no live generation
// (nil, not zero) because production propagation is still owned by #14622.
func assertDriverBuiltIdentity(t *testing.T, observed []observedTaskInfo, wantDriverType string) {
	t.Helper()
	require.NotEmpty(t, observed)
	for _, info := range observed {
		assert.Equal(t, wantDriverType, info.driverType)
		assert.False(t, info.hasGeneration, "driver must not report a generation before #14622 wires one")
		assert.NotEmpty(t, info.runID)
		assert.NotEmpty(t, info.parentTaskID)
		assert.NotEmpty(t, info.scopePath)
		assert.NotEmpty(t, info.name)
		assert.NotEqual(t, apiV2.PipelineTask_TASK_TYPE_UNSPECIFIED, info.taskType)
		assert.Nil(t, info.iterationIndex, "non-iterated task must report a nil iteration index, not zero")
	}
}

// TestContainerDriverMLflowRecoveryAcrossReplay exercises the real Container
// driver entry point across the #16733 failure window: MLflow commits a
// nested run, KFP loses plugins.mlflow.run_id, and a fresh driver invocation
// rebuilds the same identity from persisted task state.
func TestContainerDriverMLflowRecoveryAcrossReplay(t *testing.T) {
	server := newMLflowRecoveryServer(t)
	tc := NewTestContextWithRootExecuted(t, &pipelinespec.PipelineJob_RuntimeConfig{}, "test_data/cache_test.yaml")
	require.NoError(t, tc.Push("create-dataset"))
	defer func() {
		_, ok := tc.Pop()
		require.True(t, ok)
	}()

	taskSpec := tc.GetLast().GetTaskSpec()
	kubernetesExecutorConfig, err := util.LoadKubernetesExecutorConfig(tc.GetLast().GetComponentSpec(), tc.PlatformSpec)
	require.NoError(t, err)

	runContainer := func(dispatcher plugins.TaskPluginDispatcher) *apiV2.PipelineTask {
		tc.RefreshRun()
		opts := tc.setupContainerOptions(tc.RootTask, taskSpec, kubernetesExecutorConfig)
		opts.PluginDispatcher = dispatcher
		execution, err := Container(context.Background(), opts, tc.ClientManager)
		require.NoError(t, err)
		require.NotNil(t, execution)
		task, err := tc.ClientManager.KFPAPIClient().GetTask(context.Background(), &apiV2.GetTaskRequest{
			TaskId: execution.TaskID,
			RunId:  tc.Run.GetRunId(),
		})
		require.NoError(t, err)
		return task
	}

	gen0 := int64(0)
	gen1 := int64(1)

	// 1. First driver invocation commits nested run R1 and persists its ID.
	firstDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	firstTask := runContainer(firstDispatcher)
	runID1 := persistedMLflowRunID(firstTask)
	require.Equal(t, "mlflow-nested-1", runID1)
	assertDriverBuiltIdentity(t, firstDispatcher.observedInfos(), "CONTAINER")

	// 2. The driver exits before KFP persists plugins.mlflow.run_id.
	stripPersistedMLflowRunID(t, tc, firstTask)

	// 3. A fresh driver invocation reconstructs the same identity and recovers
	//    R1 instead of creating R2.
	replayDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	replayTask := runContainer(replayDispatcher)
	assert.Equal(t, runID1, persistedMLflowRunID(replayTask))
	assertDriverBuiltIdentity(t, replayDispatcher.observedInfos(), "CONTAINER")
	assert.Equal(t, 1, server.creates(), "fresh driver replay must not issue a second MLflow create")

	// 4. A manual retry at generation 1 creates a distinct nested run R2.
	manualDispatcher := newMLflowRecoveryDispatcher(t, server, &gen1)
	manualTask := runContainer(manualDispatcher)
	runID2 := persistedMLflowRunID(manualTask)
	require.Equal(t, "mlflow-nested-2", runID2)
	assert.NotEqual(t, runID1, runID2)

	// 5. Replays of each generation recover their own run with no new creates.
	replayGen0 := newMLflowRecoveryDispatcher(t, server, &gen0)
	assert.Equal(t, runID1, persistedMLflowRunID(runContainer(replayGen0)))
	replayGen1 := newMLflowRecoveryDispatcher(t, server, &gen1)
	assert.Equal(t, runID2, persistedMLflowRunID(runContainer(replayGen1)))

	assert.Equal(t, 2, server.creates())
}

// TestContainerDriverMLflowReplayWithoutGeneration documents current-main
// behavior: drivers pass a nil DriverRetryGeneration, so the MLflow handler
// cannot distinguish a replay from a manual retry and keeps the pre-#16886
// one-run-per-invocation behavior rather than adopting another attempt's run.
func TestContainerDriverMLflowReplayWithoutGeneration(t *testing.T) {
	server := newMLflowRecoveryServer(t)
	tc := NewTestContextWithRootExecuted(t, &pipelinespec.PipelineJob_RuntimeConfig{}, "test_data/cache_test.yaml")
	require.NoError(t, tc.Push("create-dataset"))
	defer func() {
		_, ok := tc.Pop()
		require.True(t, ok)
	}()

	taskSpec := tc.GetLast().GetTaskSpec()
	kubernetesExecutorConfig, err := util.LoadKubernetesExecutorConfig(tc.GetLast().GetComponentSpec(), tc.PlatformSpec)
	require.NoError(t, err)

	newDispatcher := func() plugins.TaskPluginDispatcher {
		handler, err := v2mlflow.NewMLflowTaskHandler(&commonmlflow.MLflowRuntimeConfig{
			Endpoint:     server.URL,
			ParentRunID:  "kfp-parent-run",
			ExperimentID: "exp-1",
			AuthType:     commonplugins.AuthTypeNone,
			Timeout:      "5s",
		})
		require.NoError(t, err)
		dispatcher, err := plugins.NewTaskPluginDispatcherImpl([]plugins.TaskPluginHandler{handler})
		require.NoError(t, err)
		return dispatcher
	}

	runContainer := func(dispatcher plugins.TaskPluginDispatcher) *apiV2.PipelineTask {
		tc.RefreshRun()
		opts := tc.setupContainerOptions(tc.RootTask, taskSpec, kubernetesExecutorConfig)
		opts.PluginDispatcher = dispatcher
		execution, err := Container(context.Background(), opts, tc.ClientManager)
		require.NoError(t, err)
		require.NotNil(t, execution)
		task, err := tc.ClientManager.KFPAPIClient().GetTask(context.Background(), &apiV2.GetTaskRequest{
			TaskId: execution.TaskID,
			RunId:  tc.Run.GetRunId(),
		})
		require.NoError(t, err)
		return task
	}

	first := runContainer(newDispatcher())
	runID1 := persistedMLflowRunID(first)
	require.NotEmpty(t, runID1)

	stripPersistedMLflowRunID(t, tc, first)

	// Without a generation the handler must not scope recovery to an attempt
	// identity; a replay creates a fresh nested run rather than risking a
	// manual retry adopting the failed attempt's run.
	replay := runContainer(newDispatcher())
	runID2 := persistedMLflowRunID(replay)
	require.NotEmpty(t, runID2)
	assert.NotEqual(t, runID1, runID2)
	assert.Equal(t, 2, server.creates())
}

// TestDAGDriverMLflowRecoveryAcrossReplay covers the same failure window
// through the real DAG driver entry point.
func TestDAGDriverMLflowRecoveryAcrossReplay(t *testing.T) {
	server := newMLflowRecoveryServer(t)
	tc := NewTestContextWithRootExecuted(t, &pipelinespec.PipelineJob_RuntimeConfig{}, "test_data/loop_collected_raw_Iterator.yaml")
	require.NoError(t, tc.Push("secondary-pipeline"))
	defer func() {
		_, ok := tc.Pop()
		require.True(t, ok)
	}()

	taskSpec := tc.GetLast().GetTaskSpec()

	runDAG := func(dispatcher plugins.TaskPluginDispatcher) *apiV2.PipelineTask {
		tc.RefreshRun()
		opts := tc.setupDagOptions(tc.RootTask, taskSpec, nil)
		opts.PluginDispatcher = dispatcher
		execution, err := DAG(context.Background(), opts, tc.ClientManager)
		require.NoError(t, err)
		require.NotNil(t, execution)
		task, err := tc.ClientManager.KFPAPIClient().GetTask(context.Background(), &apiV2.GetTaskRequest{
			TaskId: execution.TaskID,
			RunId:  tc.Run.GetRunId(),
		})
		require.NoError(t, err)
		return task
	}

	gen0 := int64(0)
	gen1 := int64(1)

	firstDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	firstTask := runDAG(firstDispatcher)
	runID1 := persistedMLflowRunID(firstTask)
	require.Equal(t, "mlflow-nested-1", runID1)
	assertDriverBuiltIdentity(t, firstDispatcher.observedInfos(), "DAG")

	stripPersistedMLflowRunID(t, tc, firstTask)

	replayDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	replayTask := runDAG(replayDispatcher)
	assert.Equal(t, runID1, persistedMLflowRunID(replayTask))
	assert.Equal(t, 1, server.creates(), "fresh DAG driver replay must not issue a second MLflow create")

	manualDispatcher := newMLflowRecoveryDispatcher(t, server, &gen1)
	manualTask := runDAG(manualDispatcher)
	runID2 := persistedMLflowRunID(manualTask)
	require.Equal(t, "mlflow-nested-2", runID2)
	assert.NotEqual(t, runID1, runID2)

	assert.Equal(t, 2, server.creates())
}

// TestKubernetesPlatformOpMLflowRecoveryAcrossReplay covers the Kubernetes
// driver path (kubernetesPlatformOps via the Container entry point with a
// dummy argostub image), where OnTaskStart and OnTaskEnd run inside one
// driver invocation.
//
// The first invocation fails after the MLflow nested run commits but before
// KFP persists plugins.mlflow.run_id: a reactor fails the PVC creation, the
// driver finalizes the task FAILED, and the failure path replaces
// StatusMetadata, dropping the plugin custom property. A fresh driver
// invocation then recovers the committed run by identity.
func TestKubernetesPlatformOpMLflowRecoveryAcrossReplay(t *testing.T) {
	server := newMLflowRecoveryServer(t)
	tc := NewTestContextWithRootExecuted(t, &pipelinespec.PipelineJob_RuntimeConfig{}, "test_data/nested_k8s_pvc_outputs.yaml")
	_, nestedTask := tc.RunDagDriver("nested", tc.RootTask)

	// Fail the first PVC creation so the first driver invocation terminates
	// after OnTaskStart committed the MLflow run but before the task's
	// plugins.mlflow.run_id could be persisted.
	var pvcCreateAttempts int32
	k8sClient := k8sfake.NewClientset()
	k8sClient.PrependReactor("create", "persistentvolumeclaims", func(action clienttesting.Action) (bool, runtime.Object, error) {
		if atomic.AddInt32(&pvcCreateAttempts, 1) == 1 {
			return true, nil, fmt.Errorf("simulated driver termination before PVC creation")
		}
		return false, nil, nil
	})
	tc.ClientManager = clientmanager.NewFakeClientManager(k8sClient, tc.MockAPI)

	require.NoError(t, tc.Push("createpvc"))
	defer func() {
		_, ok := tc.Pop()
		require.True(t, ok)
	}()

	taskSpec := tc.GetLast().GetTaskSpec()
	kubernetesExecutorConfig, err := util.LoadKubernetesExecutorConfig(tc.GetLast().GetComponentSpec(), tc.PlatformSpec)
	require.NoError(t, err)

	runCreatePVC := func(dispatcher plugins.TaskPluginDispatcher) (*apiV2.PipelineTask, error) {
		tc.RefreshRun()
		opts := tc.setupContainerOptions(nestedTask, taskSpec, kubernetesExecutorConfig)
		opts.PluginDispatcher = dispatcher
		execution, driverErr := Container(context.Background(), opts, tc.ClientManager)
		if driverErr != nil {
			return nil, driverErr
		}
		task, err := tc.ClientManager.KFPAPIClient().GetTask(context.Background(), &apiV2.GetTaskRequest{
			TaskId: execution.TaskID,
			RunId:  tc.Run.GetRunId(),
		})
		require.NoError(t, err)
		return task, nil
	}

	gen0 := int64(0)
	gen1 := int64(1)

	// 1. The driver commits MLflow run R1, then fails before KFP persists
	//    plugins.mlflow.run_id: the stored task carries no run ID.
	firstDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	_, firstErr := runCreatePVC(firstDispatcher)
	require.Error(t, firstErr)
	assertDriverBuiltIdentity(t, firstDispatcher.observedInfos(), "CONTAINER")
	require.Equal(t, 1, server.creates())

	tc.RefreshRun()
	var persisted *apiV2.PipelineTask
	for _, task := range tc.Run.GetTasks() {
		if task.GetName() == "createpvc" {
			persisted = task
		}
	}
	require.NotNil(t, persisted, "failed driver invocation must still persist a task row")
	assert.Empty(t, persistedMLflowRunID(persisted), "failure path must not persist plugins.mlflow.run_id")

	// 2. A fresh driver invocation reconstructs the same identity and recovers
	//    R1 instead of creating R2.
	replayDispatcher := newMLflowRecoveryDispatcher(t, server, &gen0)
	replayTask, err := runCreatePVC(replayDispatcher)
	require.NoError(t, err)
	require.Equal(t, apiV2.PipelineTask_SUCCEEDED, replayTask.GetState())
	assert.Equal(t, "mlflow-nested-1", persistedMLflowRunID(replayTask))
	assert.Equal(t, 1, server.creates(), "fresh Kubernetes-op driver replay must not issue a second MLflow create")

	// 3. A manual retry resets the task to a non-terminal state and advances
	//    the generation, producing a distinct nested run R2.
	tc.RefreshRun()
	for _, task := range tc.Run.GetTasks() {
		if task.GetName() == "createpvc" {
			task.State = apiV2.PipelineTask_RUNNING
			task.EndTime = nil
			task.StatusMetadata = &apiV2.PipelineTask_StatusMetadata{
				CustomProperties: map[string]*structpb.Value{},
			}
			_, err := tc.ClientManager.KFPAPIClient().UpdateTask(context.Background(), &apiV2.UpdateTaskRequest{
				TaskId: task.GetTaskId(),
				Task:   task,
				RunId:  task.GetRunId(),
			})
			require.NoError(t, err)
		}
	}

	manualDispatcher := newMLflowRecoveryDispatcher(t, server, &gen1)
	manualTask, err := runCreatePVC(manualDispatcher)
	require.NoError(t, err)
	runID2 := persistedMLflowRunID(manualTask)
	require.Equal(t, "mlflow-nested-2", runID2)
	assert.NotEqual(t, "mlflow-nested-1", runID2)

	assert.Equal(t, 2, server.creates())
}

// Ensure the tag filter matcher handles both MLflow filter quote styles used
// by the client: backtick-quoted (identity/idempotency lookups) and
// double-quoted (CloseOpenChildRuns).
func TestMLflowRunMatchesFilter(t *testing.T) {
	tags := map[string]string{
		commonmlflow.ParentRunTagKey:      "parent-1",
		commonmlflow.TaskLogicalKeyTagKey: "key-1",
	}
	assert.True(t, mlflowRunMatchesFilter(tags, "tags.`"+commonmlflow.ParentRunTagKey+"` = 'parent-1' AND tags.`"+commonmlflow.TaskLogicalKeyTagKey+"` = 'key-1'"))
	assert.True(t, mlflowRunMatchesFilter(tags, "tags.\""+commonmlflow.ParentRunTagKey+"\" = 'parent-1'"))
	assert.False(t, mlflowRunMatchesFilter(tags, "tags.`"+commonmlflow.TaskLogicalKeyTagKey+"` = 'other'"))
	assert.False(t, mlflowRunMatchesFilter(tags, "tags.`"+commonmlflow.ParentRunTagKey+"` = 'parent-1' AND tags.`"+commonmlflow.TaskLogicalKeyTagKey+"` = 'other'"))
	assert.True(t, mlflowRunMatchesFilter(tags, ""), "an empty filter matches everything")
}
